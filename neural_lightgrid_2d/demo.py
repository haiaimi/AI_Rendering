"""
2D 简化版 Neural Light Grid 漏光对比实验

- 3x3 probe 网格，每个 probe 存 2 阶球谐 (3 系数)
- 中间竖墙，点光源；对比「双线性权重」与「暴力联合优化权重函数」
- 不做权重扩散 / 超网络；优化后的权重可再用小 MLP 拟合（可选）
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Tuple

import os
import matplotlib

import numpy as np
from scipy.optimize import minimize


def _pick_interactive_backend() -> None:
    """优先选可弹窗的 backend；都不行就退回 Agg + 保存图片"""
    for be in ("MacOSX", "QtAgg", "Qt5Agg", "TkAgg"):
        try:
            matplotlib.use(be, force=True)
            return
        except Exception:
            continue
    matplotlib.use("Agg", force=True)


_pick_interactive_backend()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as _fm  # noqa: E402


def _setup_cjk_font() -> bool:
    """注册 macOS 常见中文字体，成功返回 True"""
    candidates_paths = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
    ]
    for p in candidates_paths:
        if os.path.exists(p):
            try:
                _fm.fontManager.addfont(p)
            except Exception:
                pass

    available = {f.name for f in _fm.fontManager.ttflist}
    for name in (
        "PingFang SC",
        "Heiti SC",
        "STHeiti",
        "Hiragino Sans GB",
        "Songti SC",
        "Arial Unicode MS",
    ):
        if name in available:
            plt.rcParams["font.sans-serif"] = [name] + plt.rcParams["font.sans-serif"]
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["axes.unicode_minus"] = False
            return True
    plt.rcParams["axes.unicode_minus"] = False
    return False


USE_CN = _setup_cjk_font()


def L(cn: str, en: str) -> str:
    """有中文字体就显示中文，否则英文"""
    return cn if USE_CN else en


# ---------------------------------------------------------------------------
# 场景
# ---------------------------------------------------------------------------


@dataclass
class Wall:
    """竖直线段墙 x = x0, y in [y0, y1]"""

    x0: float
    y0: float
    y1: float


_DISK_SAMPLES_CACHE: dict[int, np.ndarray] = {}


def _disk_samples(n: int) -> np.ndarray:
    """单位圆盘内均匀采样 (sunflower / Vogel pattern)"""
    if n in _DISK_SAMPLES_CACHE:
        return _DISK_SAMPLES_CACHE[n]
    if n <= 1:
        pts = np.array([[0.0, 0.0]])
    else:
        golden = np.pi * (3.0 - np.sqrt(5.0))
        pts = np.zeros((n, 2))
        for i in range(n):
            t = (i + 0.5) / n
            r = np.sqrt(t)
            a = i * golden
            pts[i] = (r * np.cos(a), r * np.sin(a))
    _DISK_SAMPLES_CACHE[n] = pts
    return pts


@dataclass
class PointLight:
    pos: np.ndarray  # (2,)
    intensity: float = 1.0
    radius: float = 0.0       # 0 → 理想点光源；>0 → 圆盘面光源 (产生半影)
    n_samples: int = 24       # 圆盘采样数
    # 衰减软度 k: falloff = 1/(d² + k)
    # k 大 → 衰减缓 (影响范围大), k 小 → 衰减陡 (近场强、远场弱)
    falloff_softness: float = 0.5


@dataclass
class Scene2D:
    size: float = 1.0
    walls: list[Wall] | None = None  # 可多段；None 表示无墙
    lights: list[PointLight] | None = None

    def __post_init__(self) -> None:
        if self.lights is None:
            self.lights = [
                PointLight(np.array([0.15, 0.75]), 2.0, radius=0.03),
                PointLight(np.array([0.85, 0.25]), 1.5, radius=0.03),
                PointLight(np.array([0.5, 0.95]), 1.0, radius=0.03),
            ]

    def _seg_hits_one(self, a: np.ndarray, b: np.ndarray, w: Wall) -> bool:
        x0, y0, y1 = w.x0, w.y0, w.y1
        ax, ay = a
        bx, by = b
        if (ax - x0) * (bx - x0) > 0:
            return False
        if abs(bx - ax) < 1e-12:
            return y0 <= ay <= y1 or y0 <= by <= y1
        t = (x0 - ax) / (bx - ax)
        if t < 0.0 or t > 1.0:
            return False
        y_hit = ay + t * (by - ay)
        return y0 - 1e-6 <= y_hit <= y1 + 1e-6

    def segment_intersects_wall(self, a: np.ndarray, b: np.ndarray) -> bool:
        if not self.walls:
            return False
        return any(self._seg_hits_one(a, b, w) for w in self.walls)

    def _light_sample_points(self, light: PointLight) -> np.ndarray:
        if light.radius <= 0.0:
            return light.pos[None, :]
        return light.pos[None, :] + light.radius * _disk_samples(light.n_samples)

    def _segments_blocked_vec(self, P: np.ndarray, b: np.ndarray) -> np.ndarray:
        """向量化：从一批点 P (M,2) 到单点 b 的线段是否被任一墙段挡住"""
        if not self.walls:
            return np.zeros(P.shape[0], dtype=bool)
        Ax, Ay = P[:, 0], P[:, 1]
        Bx, By = float(b[0]), float(b[1])
        blocked = np.zeros(P.shape[0], dtype=bool)
        for w in self.walls:
            same_side = (Ax - w.x0) * (Bx - w.x0) > 0
            dx = Bx - Ax
            near_zero = np.abs(dx) < 1e-12
            safe_dx = np.where(near_zero, 1.0, dx)
            t = (w.x0 - Ax) / safe_dx
            y_hit = Ay + t * (By - Ay)
            in_t = (t >= 0.0) & (t <= 1.0)
            in_y = (y_hit >= w.y0 - 1e-6) & (y_hit <= w.y1 + 1e-6)
            blocked |= (~same_side) & (~near_zero) & in_t & in_y
        return blocked

    def radiance_batch(self, P: np.ndarray, omega: np.ndarray) -> np.ndarray:
        """向量化版本：一次算 M 个点的 radiance，返回 (M,)"""
        omega = omega / (np.linalg.norm(omega) + 1e-8)
        out = np.zeros(P.shape[0])
        for light in self.lights:
            samples = self._light_sample_points(light)
            acc = np.zeros(P.shape[0])
            for s in samples:
                blocked = self._segments_blocked_vec(P, s)
                d = s[None, :] - P
                dist2 = (d * d).sum(axis=1) + 1e-8
                dist = np.sqrt(dist2)
                d_hat = d / dist[:, None]
                falloff = 1.0 / (dist2 + light.falloff_softness)
                dir_factor = 0.5 + 0.5 * np.maximum(0.0, d_hat @ omega)
                contrib = falloff * dir_factor
                contrib[blocked] = 0.0
                acc += contrib
            out += light.intensity * acc / len(samples)
        return out

    def radiance(self, p: np.ndarray, omega: np.ndarray) -> float:
        """点 p 沿方向 ω 接收的 incoming radiance。
        - 面光源：在圆盘上 N 个点采样，得到连续 0~1 的可见性，自然产生半影
        - 1/(d² + 0.04) 柔和衰减：远处仍有可见亮度
        - dir_factor = 0.5 + 0.5·max(0, ω·d̂)：保留方向性供 SH 学习
        """
        omega = omega / (np.linalg.norm(omega) + 1e-8)
        e = 0.0
        for light in self.lights:
            samples = self._light_sample_points(light)
            contrib = 0.0
            for s in samples:
                if self.segment_intersects_wall(p, s):
                    continue
                d = s - p
                dist = float(np.linalg.norm(d)) + 1e-4
                d_hat = d / dist
                falloff = 1.0 / (dist * dist + light.falloff_softness)
                dir_factor = 0.5 + 0.5 * max(0.0, float(np.dot(omega, d_hat)))
                contrib += falloff * dir_factor
            e += light.intensity * contrib / len(samples)
        return e


# ---------------------------------------------------------------------------
# 球谐 (2D, l<=2 → 5 基)
# ---------------------------------------------------------------------------

SH_BASIS_COUNT = 5


def sh_basis(omega: np.ndarray) -> np.ndarray:
    """2D L2 SH 基:
       l=0: 1
       l=1: ωx, ωy
       l=2: ωx²−ωy², 2·ωx·ωy   (即 cos 2θ, sin 2θ)
    """
    ox, oy = omega[0], omega[1]
    return np.array(
        [1.0, ox, oy, ox * ox - oy * oy, 2.0 * ox * oy], dtype=np.float64
    )


def fit_sh(samples: list[Tuple[np.ndarray, float]]) -> np.ndarray:
    """最小二乘拟合 3 系数"""
    if not samples:
        return np.zeros(SH_BASIS_COUNT)
    A = np.stack([sh_basis(om) for om, _ in samples], axis=0)
    b = np.array([v for _, v in samples])
    coeffs, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    return coeffs


def eval_sh(coeffs: np.ndarray, omega: np.ndarray) -> float:
    """两种 shape:
    - (5,) 纯 radiance SH (兼容旧逻辑)
    - (10,) 前 5 = radiance, 后 5 = visibility, 返回 R(ω) × clip(V(ω), 0, 1)
    visibility-aware eval: 即使 R(ω) 漏光给非零, V(ω) ≈ 0 也能抑制。
    """
    basis = sh_basis(omega)
    if coeffs.shape[-1] == SH_BASIS_COUNT:
        return float(np.dot(coeffs, basis))
    R = float(np.dot(coeffs[:SH_BASIS_COUNT], basis))
    V = float(np.dot(coeffs[SH_BASIS_COUNT:], basis))
    V = max(0.0, min(1.0, V))
    return R * V


# ---------------------------------------------------------------------------
# Probe 网格
# ---------------------------------------------------------------------------


def _halton1d(i: int, base: int) -> float:
    f, r = 1.0, 0.0
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def halton_2d(
    n: int,
    rng: np.random.Generator | None = None,
    skip: int = 20,
) -> np.ndarray:
    """2D Halton 低差异序列 (base 2,3) + Cranley–Patterson 随机旋转。
    rng 不为 None 时同一 seed 得到同一 deterministic 点集。"""
    pts = np.zeros((n, 2))
    for i in range(n):
        pts[i, 0] = _halton1d(i + skip, 2)
        pts[i, 1] = _halton1d(i + skip, 3)
    if rng is not None:
        shift = rng.uniform(0, 1, size=2)
        pts = (pts + shift[None, :]) % 1.0
    return pts


def make_probe_grid(n: int = 3, margin: float = 0.1, size: float = 1.0) -> np.ndarray:
    """返回 (n*n, 2) probe 位置"""
    xs = np.linspace(margin, size - margin, n)
    ys = np.linspace(margin, size - margin, n)
    pts = []
    for y in ys:
        for x in xs:
            pts.append([x, y])
    return np.array(pts, dtype=np.float64)


def bilinear_weights(
    x: np.ndarray, grid_n: int, margin: float, size: float
) -> np.ndarray:
    """对 n×n 规则网格做双线性权重，长度 n*n"""
    xs = np.linspace(margin, size - margin, grid_n)
    ys = np.linspace(margin, size - margin, grid_n)
    # 归一化到 [0, grid_n-1] 连续坐标
    gx = (x[0] - xs[0]) / (xs[-1] - xs[0] + 1e-8) * (grid_n - 1)
    gy = (x[1] - ys[0]) / (ys[-1] - ys[0] + 1e-8) * (grid_n - 1)
    ix0 = int(np.floor(gx))
    iy0 = int(np.floor(gy))
    ix0 = np.clip(ix0, 0, grid_n - 2)
    iy0 = np.clip(iy0, 0, grid_n - 2)
    tx = gx - ix0
    ty = gy - iy0
    w = np.zeros(grid_n * grid_n, dtype=np.float64)
    for di, wi in [(0, 1 - tx), (1, tx)]:
        for dj, wj in [(0, 1 - ty), (1, ty)]:
            idx = (iy0 + dj) * grid_n + (ix0 + di)
            w[idx] = wi * wj
    s = w.sum()
    if s > 1e-8:
        w /= s
    return w


# ---------------------------------------------------------------------------
# 烘焙 & 重建
# ---------------------------------------------------------------------------


def sample_directions(n_dir: int = 16) -> list[np.ndarray]:
    angles = np.linspace(0, 2 * np.pi, n_dir, endpoint=False)
    return [np.array([np.cos(a), np.sin(a)]) for a in angles]


def bake_probes(
    scene: Scene2D, probe_pos: np.ndarray, n_dir: int = 16
) -> np.ndarray:
    """每个 probe: (5,) SH 系数"""
    dirs = sample_directions(n_dir)
    coeffs = []
    for p in probe_pos:
        samples = [(om, scene.radiance(p, om)) for om in dirs]
        coeffs.append(fit_sh(samples))
    return np.stack(coeffs, axis=0)  # (P, 5)


def ground_truth_field(
    scene: Scene2D,
    res: int,
    omega: np.ndarray,
) -> np.ndarray:
    """(res, res) 标量场：给定方向 ω 的 radiance（向量化）"""
    xs = np.linspace(0, scene.size, res)
    ys = np.linspace(0, scene.size, res)
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X.ravel(), Y.ravel()], axis=1)
    return scene.radiance_batch(P, omega).reshape(res, res)


def reconstruct_naive(
    x: np.ndarray,
    probe_pos: np.ndarray,
    probe_sh: np.ndarray,
    grid_n: int,
    margin: float,
    size: float,
    omega: np.ndarray,
) -> float:
    w = bilinear_weights(x, grid_n, margin, size)
    val = 0.0
    for p, wp in enumerate(w):
        if wp > 1e-12:
            val += wp * eval_sh(probe_sh[p], omega)
    return val


def reconstruct_naive_field(
    res: int,
    probe_sh: np.ndarray,
    grid_n: int,
    margin: float,
    size: float,
    omega: np.ndarray,
) -> np.ndarray:
    """全向量化双线性重建：res×res 一次性完成"""
    probe_vals = np.array(
        [eval_sh(probe_sh[p], omega) for p in range(probe_sh.shape[0])]
    )
    xs = np.linspace(0, size, res)
    ys = np.linspace(0, size, res)
    X, Y = np.meshgrid(xs, ys)
    inner = np.linspace(margin, size - margin, grid_n)
    gx = (X - inner[0]) / (inner[-1] - inner[0] + 1e-8) * (grid_n - 1)
    gy = (Y - inner[0]) / (inner[-1] - inner[0] + 1e-8) * (grid_n - 1)
    ix0 = np.clip(np.floor(gx).astype(int), 0, grid_n - 2)
    iy0 = np.clip(np.floor(gy).astype(int), 0, grid_n - 2)
    tx = gx - ix0
    ty = gy - iy0
    field = np.zeros_like(X)
    for di, wi in ((0, 1 - tx), (1, tx)):
        for dj, wj in ((0, 1 - ty), (1, ty)):
            idx = (iy0 + dj) * grid_n + (ix0 + di)
            field += wi * wj * probe_vals[idx]
    return field


def reconstruct_opt_field(
    res: int,
    sample_xy: np.ndarray,
    weights: np.ndarray,
    probe_sh: np.ndarray,
    omega: np.ndarray,
    size: float,
    k: int = 4,
) -> np.ndarray:
    """向量化版本：对 res×res 全场用 IDW 插值最近 k 个采样点的权重再重建"""
    probe_vals = np.array(
        [eval_sh(probe_sh[p], omega) for p in range(probe_sh.shape[0])]
    )
    xs = np.linspace(0, size, res)
    ys = np.linspace(0, size, res)
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X.ravel(), Y.ravel()], axis=1)  # (M,2)
    # 距离矩阵 (M, N_samples)
    diff = P[:, None, :] - sample_xy[None, :, :]
    dist = np.sqrt((diff * diff).sum(axis=-1)) + 1e-6
    # 取最近 k 个
    idx = np.argpartition(dist, kth=k - 1, axis=1)[:, :k]  # (M, k)
    rows = np.arange(P.shape[0])[:, None]
    near_dist = dist[rows, idx]  # (M, k)
    near_w = weights[idx]  # (M, k, P)
    idw = 1.0 / near_dist
    idw /= idw.sum(axis=1, keepdims=True)
    blended = (near_w * idw[:, :, None]).sum(axis=1)  # (M, P)
    blended /= blended.sum(axis=1, keepdims=True) + 1e-8
    out = blended @ probe_vals
    return out.reshape(res, res)


def pack_weights(flat: np.ndarray, n_samples: int, n_probes: int) -> np.ndarray:
    return flat.reshape(n_samples, n_probes)


def _optimize_weights_at_point(
    gt_i: float,
    probe_vals: np.ndarray,
    w_init: np.ndarray,
    max_iter: int = 200,
) -> np.ndarray:
    """单点：min || gt - w·probe_vals ||^2, w>=0, sum(w)=1（与全局问题可分离）"""

    def objective(w: np.ndarray) -> float:
        return float((gt_i - np.dot(w, probe_vals)) ** 2)

    bounds = [(0.0, 1.0)] * len(w_init)
    constraints = {"type": "eq", "fun": lambda w: w.sum() - 1.0}
    result = minimize(
        objective,
        w_init,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": max_iter, "ftol": 1e-10},
    )
    return result.x if result.success else w_init


def optimize_weights_bruteforce(
    sample_xy: np.ndarray,
    gt: np.ndarray,
    probe_sh: np.ndarray,
    omega: np.ndarray,
    grid_n: int = 3,
    margin: float = 0.1,
    size: float = 1.0,
    max_iter: int = 200,
) -> np.ndarray:
    """
    对每个采样点 x_i 暴力求最优权重 w_{p,i}：
      min ( gt(x_i) - Σ_p w_p · L_p(ω) )²
      s.t. w_p >= 0, Σ_p w_p = 1

    目标在 i 上可分离；PPT 的全局耦合来自各 probe 的 Φ_p 支撑重叠，
    这里用离散采样近似，每点独立解一组凸问题即可。
    """
    n_samples = sample_xy.shape[0]
    n_probes = probe_sh.shape[0]
    probe_vals = np.array([eval_sh(probe_sh[p], omega) for p in range(n_probes)])
    weights = np.zeros((n_samples, n_probes))
    for i, x in enumerate(sample_xy):
        w0 = bilinear_weights(x, grid_n, margin, size)
        weights[i] = _optimize_weights_at_point(
            gt[i], probe_vals, w0, max_iter=max_iter
        )
    return weights


def diffuse_weights_ppt_style(
    scene: Scene2D,
    sample_xy: np.ndarray,
    probe_pos: np.ndarray,
    grid_n: int,
    margin: float,
    size: float,
    k_neighbors: int = 32,
    n_passes: int = 2,
    sigma: float | None = None,
    verbose: bool = True,
) -> np.ndarray:
    """PPT 风格 weight diffusion: 返回 (N, P) 权重矩阵。

    Step 0 (initialization):
        对每个 (probe p, sample x_i):
            visible(probe_p → x_i)  →  W = trilinear_kernel(x_i)[p]
            occluded               →  W = 0

    Step 1, 2 (diffusion passes, 重复 n_passes 次):
        对每个 W[i, p] == 0 的格子:
            收集 i 的 k 个最近邻中"与 i 互相可见 且 W[j, p] > 0"的邻居 j,
            用 Gaussian falloff 做加权平均: W[i, p] = Σ G(d) · W[j, p] / Σ G(d)

    sigma=None 时用 sample 平均最近邻距离自动设置 (Gaussian 在 k 邻居范围
    内自然衰减)。
    """
    N = sample_xy.shape[0]
    P = probe_pos.shape[0]

    # === Step 0: 可见性 + trilinear 初始化 ===
    W = np.zeros((N, P))
    visible_pi = np.zeros((N, P), dtype=bool)  # probe p 可见 sample i 的 mask
    tri_all = np.zeros((N, P))                 # 每个 sample 的 trilinear 系数
    for i, x in enumerate(sample_xy):
        tri_all[i] = bilinear_weights(x, grid_n, margin, size)
    for p in range(P):
        blocked = scene._segments_blocked_vec(sample_xy, probe_pos[p])
        visible_pi[:, p] = ~blocked
        W[:, p] = tri_all[:, p] * visible_pi[:, p]
    init_zeros = (W.sum(axis=1) < 1e-6).sum()
    if verbose:
        print(f"  [init] {N} samples × {P} probes, 全 0 行: {init_zeros}")

    # === 预计算 sample 间最近邻 + 互相可见性 ===
    diff = sample_xy[:, None, :] - sample_xy[None, :, :]
    dist = np.sqrt((diff * diff).sum(axis=-1))
    np.fill_diagonal(dist, np.inf)
    k = min(k_neighbors, N - 1)
    idx = np.argpartition(dist, kth=k - 1, axis=1)[:, :k]    # (N, k)
    # 邻居距离 (N, k)
    nbr_dist = np.take_along_axis(dist, idx, axis=1)

    # 邻居互相可见性: 对每个 sample i, 检查 i ↔ idx[i, kk] 是否被墙挡
    # 用 _segments_blocked_vec 批处理: 固定 b=sample_xy[i], P=sample_xy[idx[i]]
    visible_nn = np.zeros((N, k), dtype=bool)
    for i in range(N):
        nbrs = sample_xy[idx[i]]
        blocked = scene._segments_blocked_vec(nbrs, sample_xy[i])
        visible_nn[i] = ~blocked

    # 高斯衰减 sigma 自动: 邻居平均距离
    if sigma is None:
        sigma = float(nbr_dist.mean())
    if verbose:
        print(
            f"  [neighbors] k={k}, "
            f"邻居距离均值={nbr_dist.mean():.4f}, "
            f"sigma (Gaussian)={sigma:.4f}"
        )
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    gauss_nn = np.exp(-(nbr_dist ** 2) * inv_2s2)  # (N, k)

    # === Step 1, 2: diffusion passes ===
    for pass_idx in range(n_passes):
        # 收集邻居 W 值: nbr_W (N, k, P)
        nbr_W = W[idx]  # numpy fancy indexing: idx is (N, k), W is (N, P) → (N, k, P)
        # 邻居权重: 只考虑"互相可见 + W>0"的邻居
        # mask (N, k, P): 邻居可见 (N, k, 1) × W>0 (N, k, P)
        nn_mask = visible_nn[:, :, None] & (nbr_W > 1e-9)
        # 邻居 Gaussian 系数 (N, k, P): 按 mask 屏蔽
        coef = gauss_nn[:, :, None] * nn_mask
        coef_sum = coef.sum(axis=1)  # (N, P)
        # 加权平均
        with np.errstate(invalid="ignore", divide="ignore"):
            W_new = (coef * nbr_W).sum(axis=1) / np.maximum(coef_sum, 1e-12)
        # 只覆盖"原本 W==0"的格子, 已经有权重的格子保持不变
        update_mask = (W == 0) & (coef_sum > 1e-9)
        W = np.where(update_mask, W_new, W)
        if verbose:
            filled = ((W > 1e-9).sum(axis=1) > 0).sum()
            print(f"  [pass {pass_idx + 1}] 现有非零行: {filled}/{N}")

    # 行归一化, 让每个 sample 的 W 和为 1 (跟 SLSQP 的 sum=1 约束一致)
    s = W.sum(axis=1, keepdims=True)
    W = np.where(s > 1e-9, W / np.maximum(s, 1e-12), W)
    return W


def reconstruct_optimized(
    x: np.ndarray,
    sample_xy: np.ndarray,
    weights: np.ndarray,
    probe_sh: np.ndarray,
    omega: np.ndarray,
) -> float:
    """用最近邻采样点上的优化权重（演示用）；完整版应对每个 x 有连续 Φ_p"""
    dists = np.linalg.norm(sample_xy - x, axis=1)
    i = int(np.argmin(dists))
    w = weights[i]
    val = 0.0
    for p, wp in enumerate(w):
        if wp > 1e-12:
            val += wp * eval_sh(probe_sh[p], omega)
    return val


def reconstruct_optimized_interp(
    x: np.ndarray,
    sample_xy: np.ndarray,
    weights: np.ndarray,
    probe_sh: np.ndarray,
    omega: np.ndarray,
    k: int = 4,
) -> float:
    """IDW 插值权重场，使连续位置也可评估"""
    dists = np.linalg.norm(sample_xy - x, axis=1) + 1e-6
    idx = np.argsort(dists)[:k]
    w_idw = 1.0 / dists[idx]
    w_idw /= w_idw.sum()
    w = np.zeros(weights.shape[1])
    for j, ii in enumerate(idx):
        w += w_idw[j] * weights[ii]
    w /= w.sum() + 1e-8
    return float(w @ np.array([eval_sh(probe_sh[p], omega) for p in range(len(w))]))


# ---------------------------------------------------------------------------
# 可选：小 MLP 拟合单个 probe 的权重函数（局部坐标）
# ---------------------------------------------------------------------------


_LEAKY = 0.01


def _leaky(z: np.ndarray) -> np.ndarray:
    return np.where(z > 0, z, _LEAKY * z)


def _dleaky(z: np.ndarray) -> np.ndarray:
    return np.where(z > 0, 1.0, _LEAKY)


def _init_mlp(
    in_dim: int,
    hidden: int,
    out_dim: int,
    n_hidden: int,
    rng: np.random.Generator,
    zero_init_last: bool = False,
) -> list[dict]:
    """初始化 in_dim → [hidden]×n_hidden → out_dim 的全连接网络。
    He 初始化 (LeakyReLU 配套): std = sqrt(2 / fan_in)。
    zero_init_last=True 时末层权重为 0 (用于乘性/对数修正网络, 起步 ≡ identity)。
    """
    layers = []
    layers.append({
        "W": rng.normal(0, np.sqrt(2.0 / in_dim), size=(in_dim, hidden)),
        "b": np.zeros(hidden),
    })
    for _ in range(n_hidden - 1):
        layers.append({
            "W": rng.normal(0, np.sqrt(2.0 / hidden),
                            size=(hidden, hidden)),
            "b": np.zeros(hidden),
        })
    # 末层用 Xavier 风格更稳 (sqrt(1/fan_in)), 对回归输出避免方差过大
    last_W = (
        np.zeros((hidden, out_dim))
        if zero_init_last
        else rng.normal(0, np.sqrt(1.0 / hidden), size=(hidden, out_dim))
    )
    layers.append({"W": last_W, "b": np.zeros(out_dim)})
    return layers


def _fourier_encode(X: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """位置编码: 2D 坐标 → [sin(f·x), cos(f·x), sin(f·y), cos(f·y)] for f in freqs。
    输出维度 = 4 · len(freqs)。
    """
    proj = X[:, :, None] * freqs[None, None, :]
    proj = proj.reshape(X.shape[0], -1)
    return np.concatenate([np.sin(proj), np.cos(proj)], axis=1)


def _maybe_encode(params: dict, X: np.ndarray) -> np.ndarray:
    freqs = params.get("fourier_freqs")
    if freqs is None or len(freqs) == 0:
        return X
    return _fourier_encode(X, freqs)


def _mlp_forward(layers: list[dict], X: np.ndarray) -> tuple:
    """前向: 返回 (out, zs, activations) 用于反传。
    注意: X 此时应已是 (可能) Fourier 编码后的特征。
    """
    a = X
    zs = []
    acts = [a]
    L = len(layers)
    for i, ly in enumerate(layers):
        z = a @ ly["W"] + ly["b"]
        zs.append(z)
        a = _leaky(z) if i < L - 1 else z
        acts.append(a)
    return a, zs, acts


def _mlp_backward(
    layers: list[dict], zs: list, acts: list, d_out: np.ndarray
) -> list[tuple]:
    """反向传播: 返回每层的 (dW, db)"""
    grads = [None] * len(layers)
    d = d_out
    for i in range(len(layers) - 1, -1, -1):
        a_in = acts[i]
        dW = a_in.T @ d
        db = d.sum(axis=0)
        grads[i] = (dW, db)
        if i > 0:
            d_a = d @ layers[i]["W"].T
            d = d_a * _dleaky(zs[i - 1])
    return grads


def _mlp_apply_grads(
    layers: list[dict],
    grads: list[tuple],
    cur_lr: float,
    clip_norm: float | None = None,
    weight_decay: float = 0.0,
) -> None:
    for ly, (dW, db) in zip(layers, grads):
        if weight_decay > 0.0:
            dW = dW + weight_decay * ly["W"]
        if clip_norm is not None:
            n = np.linalg.norm(dW)
            if n > clip_norm:
                dW = dW * (clip_norm / n)
            n = np.linalg.norm(db)
            if n > clip_norm:
                db = db * (clip_norm / n)
        ly["W"] -= cur_lr * dW
        ly["b"] -= cur_lr * db


def _make_fourier_freqs(
    n_freqs: int, sigma: float = 6.0
) -> np.ndarray:
    """生成 log-spaced 频率: [σ·2^0, σ·2^1, ..., σ·2^(n_freqs-1)]"""
    if n_freqs <= 0:
        return np.array([])
    return sigma * (2.0 ** np.arange(n_freqs))


def train_weight_mlp(
    support_xy: np.ndarray,
    target_w: np.ndarray,
    hidden: int = 16,
    n_hidden: int = 3,
    n_freqs: int = 3,
    fourier_sigma: float = 2.5,
    weight_decay: float = 1e-3,
    steps: int = 3000,
    lr: float = 0.02,
    seed: int = 0,
) -> dict:
    """通用 MLP: [Fourier 编码] → [hidden] × n_hidden → 1, LeakyReLU + He 初始化。
    n_freqs=0 时退化为直接喂坐标 (有 spectral bias)。
    σ 控制最低频, 最高频 ≈ σ·2^(n_freqs-1)。σ 过大会让 MLP 在样本之间
    产生高频 oscillation, 与 opt_weights 的跳变噪声叠加 → 黑斑伪影。
    """
    rng = np.random.default_rng(seed)
    freqs = _make_fourier_freqs(n_freqs, fourier_sigma)
    X = support_xy.astype(np.float64)
    if n_freqs > 0:
        X_enc = _fourier_encode(X, freqs)
        in_dim = 4 * n_freqs
    else:
        X_enc = X
        in_dim = X.shape[1]
    layers = _init_mlp(in_dim, hidden, 1, n_hidden, rng)

    y = target_w.reshape(-1, 1).astype(np.float64)
    N = max(1, len(y))

    loss = float("inf")
    for step in range(steps):
        cur_lr = lr * (0.5 ** (step // max(1, steps // 3)))
        out, zs, acts = _mlp_forward(layers, X_enc)
        err = out - y
        loss = float(np.mean(err * err))
        if loss < 1e-9:
            break
        grads = _mlp_backward(layers, zs, acts, 2 * err / N)
        _mlp_apply_grads(
            layers, grads, cur_lr, weight_decay=weight_decay,
        )

    return {"layers": layers, "loss": loss, "fourier_freqs": freqs}


def mlp_eval(params: dict, x: np.ndarray) -> float:
    if params.get("is_product"):
        return float(product_field_eval_batch(params, x[None, :])[0])
    Xe = _maybe_encode(params, x[None, :])
    out, _, _ = _mlp_forward(params["layers"], Xe)
    return float(out.ravel()[0])


def mlp_eval_batch(params: dict, X: np.ndarray) -> np.ndarray:
    """批量评估：X (M,2) → (M,)。
    自动识别 product field (含 'is_product' key) 并分流到对应评估。
    """
    if params.get("is_product"):
        return product_field_eval_batch(params, X)
    Xe = _maybe_encode(params, X)
    out, _, _ = _mlp_forward(params["layers"], Xe)
    return out.ravel()


# ---------- Product Field (PPT) ----------------------------------------
# W(x) = ReLU_field(x) × sigmoid(Sigmoid_field(x))
# 两个独立小 MLP 相乘:
#   ReLU 分支: 分段线性 → 表达硬边/平滑区
#   Sigmoid 分支: 输出 [0,1] → 局部门控 (能做任意陡的 0/1 切换)


def _product_field_forward(
    relu_layers: list[dict], sig_layers: list[dict], X: np.ndarray
) -> tuple:
    """前向: 返回 (pred, R_out, sig, R_zs, R_acts, S_zs, S_acts)"""
    R_out, R_zs, R_acts = _mlp_forward(relu_layers, X)  # (N,1)
    S_out, S_zs, S_acts = _mlp_forward(sig_layers, X)   # raw logit
    sig = 1.0 / (1.0 + np.exp(-np.clip(S_out, -30, 30)))
    pred = R_out * sig
    return pred, R_out, sig, R_zs, R_acts, S_zs, S_acts


def product_field_eval_batch(
    params: dict, X: np.ndarray
) -> np.ndarray:
    Xe = _maybe_encode(
        {"fourier_freqs": params.get("fourier_freqs")}, X
    )
    pred, *_ = _product_field_forward(
        params["relu_layers"], params["sig_layers"], Xe
    )
    return pred.ravel()


def train_product_field(
    support_xy: np.ndarray,
    target_w: np.ndarray,
    hidden: int = 8,
    n_hidden: int = 2,
    n_freqs: int = 0,
    fourier_sigma: float = 2.5,
    weight_decay: float = 1e-4,
    steps: int = 6000,
    lr: float = 0.02,
    seed: int = 0,
) -> dict:
    """Product Field 训练: pred = ReLU_MLP(x) · sigmoid(Sigmoid_MLP(x))
    两个 MLP 共用输入 (含可选 Fourier 编码), 独立参数, 联合反传。
    默认不用 Fourier (PPT 风格), 调用方可显式开启。
    """
    rng = np.random.default_rng(seed)
    freqs = _make_fourier_freqs(n_freqs, fourier_sigma)
    X = support_xy.astype(np.float64)
    if n_freqs > 0:
        X_enc = _fourier_encode(X, freqs)
        in_dim = 4 * n_freqs
    else:
        X_enc = X
        in_dim = X.shape[1]

    relu_layers = _init_mlp(in_dim, hidden, 1, n_hidden, rng)
    # sigmoid 分支末层 b 偏正一点, 让 sigmoid 起步偏 1 (避免一开始整体被乘成 0)
    sig_layers = _init_mlp(in_dim, hidden, 1, n_hidden,
                           np.random.default_rng(seed + 9999))
    sig_layers[-1]["b"] += 2.0

    y = target_w.reshape(-1, 1).astype(np.float64)
    N = max(1, len(y))

    loss = float("inf")
    for step in range(steps):
        cur_lr = lr * (0.5 ** (step // max(1, steps // 3)))
        pred, R_out, sig, R_zs, R_acts, S_zs, S_acts = (
            _product_field_forward(relu_layers, sig_layers, X_enc)
        )
        err = pred - y
        loss = float(np.mean(err * err))
        if loss < 1e-9:
            break
        d_pred = 2.0 * err / N
        # d/dR (out) = d_pred · sig
        d_R = d_pred * sig
        # d/dS (raw logit) = d_pred · R · sig · (1-sig)
        d_S = d_pred * R_out * sig * (1.0 - sig)

        R_grads = _mlp_backward(relu_layers, R_zs, R_acts, d_R)
        S_grads = _mlp_backward(sig_layers, S_zs, S_acts, d_S)
        _mlp_apply_grads(relu_layers, R_grads, cur_lr,
                         weight_decay=weight_decay)
        _mlp_apply_grads(sig_layers, S_grads, cur_lr,
                         weight_decay=weight_decay)

    return {
        "is_product": True,
        "relu_layers": relu_layers,
        "sig_layers": sig_layers,
        "fourier_freqs": freqs,
        "loss": loss,
    }


def train_per_probe_product_fields(
    probe_pos: np.ndarray,
    sample_xy: np.ndarray,
    target_weights: np.ndarray,
    hidden: int = 8,
    n_hidden: int = 2,
    n_freqs: int = 0,
    fourier_sigma: float = 2.5,
    weight_decay: float = 1e-4,
    steps: int = 6000,
    lr: float = 0.02,
    probe_masks: list[np.ndarray] | None = None,
) -> list[dict]:
    """每 probe 一个 Product Field, 监督 target_weights[:, p]。"""
    nets: list[dict] = []
    used = []
    for p in range(probe_pos.shape[0]):
        if probe_masks is not None:
            mask = probe_masks[p]
            local_xy = sample_xy[mask] - probe_pos[p][None, :]
            target = target_weights[mask, p]
        else:
            local_xy = sample_xy - probe_pos[p][None, :]
            target = target_weights[:, p]
        used.append(len(local_xy))
        net = train_product_field(
            local_xy, target,
            hidden=hidden, n_hidden=n_hidden,
            n_freqs=n_freqs, fourier_sigma=fourier_sigma,
            weight_decay=weight_decay,
            steps=steps, lr=lr, seed=p,
        )
        nets.append(net)
    print(f"  per-probe Product Field 训练点数: {used}")
    return nets


def kidw_interpolate_weights(
    query_xy: np.ndarray,
    sample_xy: np.ndarray,
    weights: np.ndarray,
    k: int = 8,
) -> np.ndarray:
    """对每个 query 点, 用 K 最近邻 + IDW 从 weights 插值。
    query_xy (M,2), sample_xy (N,2), weights (N,P) → 返回 (M,P)。

    与"先在 sample_xy 上 smooth_weights_knn, 再读对应点"相比, 这里 query
    点不必是 sample_xy 的子集 —— 等价于"训练点 ≠ 权重点"的设置, 自动
    在空间上平滑 (k 越大越平滑)。
    """
    M = query_xy.shape[0]
    diff = query_xy[:, None, :] - sample_xy[None, :, :]
    dist = np.sqrt((diff * diff).sum(axis=-1)) + 1e-6
    idx = np.argpartition(dist, kth=k - 1, axis=1)[:, :k]
    out = np.zeros((M, weights.shape[1]))
    for i in range(M):
        near = dist[i, idx[i]]
        w_idw = 1.0 / near
        w_idw /= w_idw.sum()
        out[i] = (w_idw[:, None] * weights[idx[i]]).sum(axis=0)
    return out


def smooth_weights_knn(
    sample_xy: np.ndarray,
    weights: np.ndarray,
    k: int = 12,
) -> np.ndarray:
    """对每个 probe 的离散权重做 KNN+IDW 平滑。
    PPT 里 Φ_p 由扩散生成本身就平滑；我们的 opt_weights 是逐点 SLSQP 的
    跳变特解，必须先平滑再喂给 MLP，否则 MLP 学到的是噪声目标。
    """
    M = weights.shape[0]
    out = np.zeros_like(weights)
    diff = sample_xy[:, None, :] - sample_xy[None, :, :]
    dist = np.sqrt((diff * diff).sum(axis=-1)) + 1e-6
    idx = np.argpartition(dist, kth=k - 1, axis=1)[:, :k]
    for i in range(M):
        near = dist[i, idx[i]]
        w_idw = 1.0 / near
        w_idw /= w_idw.sum()
        out[i] = (w_idw[:, None] * weights[idx[i]]).sum(axis=0)
    return out


def train_per_probe_mlps(
    probe_pos: np.ndarray,
    sample_xy: np.ndarray,
    opt_weights: np.ndarray,
    hidden: int = 16,
    n_hidden: int = 3,
    n_freqs: int = 3,
    fourier_sigma: float = 2.5,
    weight_decay: float = 1e-3,
    steps: int = 3000,
    lr: float = 0.02,
    smooth_k: int = 0,
    probe_masks: list[np.ndarray] | None = None,
) -> list[dict]:
    """监督版：每 probe 一个独立 MLP, 拟合 opt_weights[:, p]。
    probe_masks: 长度 = n_probes 的 bool 数组列表, 指定每个 probe 用哪些 sample 训练。
                 None 时用全部 sample。
    """
    targets_all = (
        smooth_weights_knn(sample_xy, opt_weights, k=smooth_k)
        if smooth_k > 0 else opt_weights
    )
    nets: list[dict] = []
    used = []
    for p in range(probe_pos.shape[0]):
        if probe_masks is not None:
            mask = probe_masks[p]
            local_xy = sample_xy[mask] - probe_pos[p][None, :]
            target = targets_all[mask, p]
        else:
            local_xy = sample_xy - probe_pos[p][None, :]
            target = targets_all[:, p]
        used.append(len(local_xy))
        net = train_weight_mlp(
            local_xy, target, hidden=hidden, n_hidden=n_hidden,
            n_freqs=n_freqs, fourier_sigma=fourier_sigma,
            weight_decay=weight_decay,
            steps=steps, lr=lr, seed=p,
        )
        nets.append(net)
    print(f"  per-probe 训练点数: {used}")
    return nets


def train_per_probe_mlps_e2e(
    probe_pos: np.ndarray,
    sample_xy: np.ndarray,
    gt_samples: np.ndarray,
    probe_sh: np.ndarray,
    omega: np.ndarray,
    hidden: int = 16,
    n_hidden: int = 3,
    n_freqs: int = 4,
    fourier_sigma: float = 6.0,
    steps: int = 4000,
    lr: float = 0.01,
    init_from: list[dict] | None = None,
    bilinear_init_args: tuple | None = None,
) -> list[dict]:
    """端到端硬训练：N 个 probe 的 MLP 一起更新, 直接最小化重建误差。

    W_p(x) = bilinear_p(x) · exp(MLP_p(local_x))，MLP 输出对数修正
    （初始为 0 时 W ≡ bilinear，等价于"非漏光修正"）。

        loss = Σ_i ( gt_i − Σ_p W_p(x_i)·L_p(ω) )² + λ·‖MLP‖²
    """
    n_probes = probe_pos.shape[0]
    probe_vals = np.array(
        [eval_sh(probe_sh[p], omega) for p in range(n_probes)]
    )
    N = sample_xy.shape[0]
    y = gt_samples.reshape(-1, 1)

    rng = np.random.default_rng(0)
    freqs = _make_fourier_freqs(n_freqs, fourier_sigma)
    in_dim = 4 * n_freqs if n_freqs > 0 else 2
    if init_from is not None:
        nets = [dict(n) for n in init_from]
    else:
        nets = [
            {
                "layers": _init_mlp(in_dim, hidden, 1, n_hidden, rng,
                                    zero_init_last=True),
                "fourier_freqs": freqs,
            }
            for _ in range(n_probes)
        ]
    local_xys = [sample_xy - probe_pos[p][None, :] for p in range(n_probes)]
    local_xys_enc = [_maybe_encode(nets[p], local_xys[p])
                     for p in range(n_probes)]

    bil = None
    if bilinear_init_args is not None:
        grid_n, margin, size = bilinear_init_args
        bil = np.zeros((N, n_probes))
        for i, x in enumerate(sample_xy):
            bil[i] = bilinear_weights(x, grid_n, margin, size)

    reg_l2 = 0.01

    loss = float("inf")
    for step in range(steps):
        cur_lr = lr * (0.5 ** (step // max(1, steps // 3)))

        fwd_cache = []
        M_raw = np.zeros((N, n_probes))
        for p, net in enumerate(nets):
            out, zs, acts = _mlp_forward(net["layers"], local_xys_enc[p])
            fwd_cache.append((zs, acts))
            M_raw[:, p] = out.ravel()

        M_clip = np.clip(M_raw, -3.0, 3.0)
        exp_m = np.exp(M_clip)
        W_pred = bil * exp_m if bil is not None else exp_m
        pred = (W_pred * probe_vals[None, :]).sum(axis=1, keepdims=True)
        err = pred - y
        loss = float(np.mean(err * err))
        l2 = sum(
            float(sum(np.sum(ly["W"] ** 2) for ly in n["layers"]))
            for n in nets
        )
        loss += reg_l2 * l2 / max(1, N)

        d_out_loss = 2 * err / N
        clip_mask = (M_raw == M_clip).astype(np.float64)
        for p, net in enumerate(nets):
            d_M_p = (
                d_out_loss * probe_vals[p] * W_pred[:, p:p + 1]
                * clip_mask[:, p:p + 1]
            )
            zs, acts = fwd_cache[p]
            grads = _mlp_backward(net["layers"], zs, acts, d_M_p)
            grads = [
                (dW + 2 * reg_l2 * ly["W"] / max(1, N), db)
                for ly, (dW, db) in zip(net["layers"], grads)
            ]
            _mlp_apply_grads(net["layers"], grads, cur_lr, clip_norm=1.0)
    for net in nets:
        net["loss"] = loss
    return nets


def reconstruct_mlp_field(
    res: int,
    probe_pos: np.ndarray,
    probe_sh: np.ndarray,
    mlps: list[dict],
    omega: np.ndarray,
    size: float,
    mode: str = "absolute",
    normalize: bool = True,
    bilinear_args: tuple | None = None,
    support_half: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """全场重建。
    mode:
      - 'absolute'        : W_p = clip(MLP_p, 0) · hat(local_xy, support_half)
        其中 hat 是双线性 tent 核 (box 外为 0)。这等价于让 MLP 在标准
        trilinear 核上做几何感知修正——支撑域有限, 不会发散外推。
      - 'multiplicative'  : W = bilinear · exp(MLP)
    """
    n_probes = probe_pos.shape[0]
    probe_vals = np.array([eval_sh(probe_sh[p], omega) for p in range(n_probes)])
    xs = np.linspace(0, size, res)
    ys = np.linspace(0, size, res)
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X.ravel(), Y.ravel()], axis=1)
    W = np.zeros((P.shape[0], n_probes))
    locals_all = []
    for p, net in enumerate(mlps):
        local = P - probe_pos[p][None, :]
        locals_all.append(local)
        W[:, p] = mlp_eval_batch(net, local)

    if mode == "multiplicative":
        if bilinear_args is None:
            raise ValueError("multiplicative 模式需要 bilinear_args")
        grid_n, margin = bilinear_args
        bil = np.zeros_like(W)
        for i, x in enumerate(P):
            bil[i] = bilinear_weights(x, grid_n, margin, size)
        W = bil * np.exp(np.clip(W, -3.0, 3.0))
    elif mode == "absolute":
        W = np.clip(W, 0.0, None)
        # Plateau-tent: box 中心 [0, plateau*h] 内 hat=1 (不衰减),
        # 外圈 [plateau*h, h] 线性衰减到 0, |x|>h 处=0
        # 动机: MLP target = step0 = trilinear×visibility 已含 tent shape,
        # 再乘完整 linear tent 会二次衰减 → 中心被夸大、边缘被压扁
        # plateau-tent 只在 box 最外圈裁剪 extrapolation, 内部保持 MLP 原值
        if support_half is not None and support_half > 0:
            plateau = 0.5  # 中心 50% box 内不衰减
            denom = max(1.0 - plateau, 1e-6)
            for p, local in enumerate(locals_all):
                tx = np.abs(local[:, 0]) / support_half
                ty = np.abs(local[:, 1]) / support_half
                hx = np.clip((1.0 - tx) / denom, 0.0, 1.0)
                hy = np.clip((1.0 - ty) / denom, 0.0, 1.0)
                W[:, p] *= hx * hy
    else:
        raise ValueError(f"未知 mode: {mode}")

    if normalize:
        s = W.sum(axis=1, keepdims=True)
        # 远处所有 probe tent 都接近 0 → fallback 到 0 (背景黑, 合理)
        W = np.where(s > 1e-6, W / np.maximum(s, 1e-8), 0.0)
    field = (W @ probe_vals).reshape(res, res)
    return field, W.reshape(res, res, n_probes)


# ---------------------------------------------------------------------------
# 可视化
# ---------------------------------------------------------------------------


def run_demo(
    seed: int = 42,
    res: int = 120,
    num_samples: int = 8000,
) -> None:
    rng = np.random.default_rng(seed)
    scene = Scene2D(
        walls=[
            # 中间一面竖墙, 中间留洞 y∈[0.40, 0.60]
            # 墙 x=0.614, 介于 probe x=0.557 与 0.671 之间 (8×8 grid, 间距≈0.114)
            Wall(x0=0.614, y0=0.00, y1=0.40),
            Wall(x0=0.614, y0=0.60, y1=1.00),
        ],
        lights=[
            # 两个高亮度大范围光源, 都在墙左侧 (x < 0.5)
            # falloff_softness 较大 → 光能传得远, 让"通过洞口照射右侧"
            # 与"被墙挡住的右侧上下区域"形成鲜明对比 → 漏光最容易暴露
            PointLight(np.array([0.35, 0.30]), 2.5, radius=0.05,
                       falloff_softness=1.0),
            PointLight(np.array([0.35, 0.75]), 2.5, radius=0.05,
                       falloff_softness=1.0),
        ],
    )

    grid_n = 8
    margin = 0.1
    probe_pos = make_probe_grid(grid_n, margin, scene.size)
    probe_sh = bake_probes(scene, probe_pos)
    # 调试: 打印每个 probe 烘焙时能看到哪些光源 (通过墙壁遮挡测试)
    print("\n[Probe 烘焙 visibility 调试]")
    for p_idx, pp in enumerate(probe_pos):
        visible_lights = []
        for li, lt in enumerate(scene.lights):
            # 用 light 中心做近似 visibility (实际烘焙是 disk 采样)
            if not scene.segment_intersects_wall(pp, lt.pos):
                visible_lights.append(li)
        print(
            f"  probe {p_idx:2d} @ ({pp[0]:.2f}, {pp[1]:.2f}): "
            f"看到光源 {visible_lights} / {len(scene.lights)}"
        )

    omega = np.array([1.0, 0.0])  # 观察方向：向右看（光源也在右侧）
    gt_field = ground_truth_field(scene, res, omega)

    # 训练采样点（粗网格）
    # Halton 低差异序列：方差远低于纯均匀采样，覆盖更均匀
    halton = halton_2d(num_samples, rng=rng)
    sample_xy = margin + halton * (scene.size - 2 * margin)
    gt_samples = scene.radiance_batch(sample_xy, omega)

    print(f"训练采样点: {len(sample_xy)}, probe 数: {len(probe_pos)}")
    opt_weights = optimize_weights_bruteforce(
        sample_xy,
        gt_samples,
        probe_sh,
        omega,
        grid_n=grid_n,
        margin=margin,
        size=scene.size,
    )

    xs = np.linspace(0, scene.size, res)
    ys = np.linspace(0, scene.size, res)
    naive_field = reconstruct_naive_field(
        res, probe_sh, grid_n, margin, scene.size, omega
    )
    opt_field = reconstruct_opt_field(
        res, sample_xy, opt_weights, probe_sh, omega, scene.size, k=4
    )

    err_naive = naive_field - gt_field
    err_opt = opt_field - gt_field
    mse_naive = float(np.mean(err_naive**2))
    mse_opt = float(np.mean(err_opt**2))
    print(f"MSE 双线性(漏光): {mse_naive:.6f}")
    print(f"MSE 优化权重(SLSQP): {mse_opt:.6f}")

    # ===== Step 0 only: trilinear + visibility (NO diffusion) =====
    # 不做扩散, 直接 probe→sample 可见性 + trilinear 初始化作为 MLP 目标
    # 墙后被挡的点对应 probe 权重 = 0 → 容易看到"硬 cliff"和"全 0 行"
    print("\n[Step 0 only] 可见性 + trilinear 初始化, 无扩散 ...")
    diff_weights = diffuse_weights_ppt_style(
        scene, sample_xy, probe_pos, grid_n, margin, scene.size,
        k_neighbors=32, n_passes=0, sigma=None,
    )
    # 用 step0 权重重建场, 作为"未扩散权重"的理论上限
    diff_field = reconstruct_opt_field(
        res, sample_xy, diff_weights, probe_sh, omega, scene.size, k=4
    )
    err_diff = diff_field - gt_field
    mse_diff = float(np.mean(err_diff**2))
    print(f"MSE 未扩散权重(step 0): {mse_diff:.6f}")

    # 监督训练 (PPT 风格)：每 probe 一个独立小 MLP, 用 probe 附近的
    # 采样点 + diff_weights[:, p] 作为监督目标，独立训练，不耦合。
    # 训练范围: 以 probe 为中心, 边长 = 2 × probe 间距的正方形
    # (与双线性 / 三线性插值的支撑域一致, 对应 PPT 中 Φ_p 的有效范围)
    probe_spacing = (scene.size - 2 * margin) / (grid_n - 1)
    half_box = probe_spacing  # 半边长
    probe_masks = []
    for p in range(probe_pos.shape[0]):
        dx = np.abs(sample_xy[:, 0] - probe_pos[p, 0])
        dy = np.abs(sample_xy[:, 1] - probe_pos[p, 1])
        probe_masks.append((dx <= half_box) & (dy <= half_box))
    print(
        f"\n监督训练 per-probe 小 MLP "
        f"(target=step 0 weights, no diffusion, "
        f"box=±{half_box:.2f} → 边长 {2*half_box:.2f}, "
        f"=2 × probe 间距 {probe_spacing:.2f}) ..."
    )
    mlp_hidden, mlp_layers, mlp_freqs = 8, 2, 3
    # MLP 监督目标 = step 0 (trilinear + visibility), 无扩散
    mlp_target_weights = diff_weights
    mlps = train_per_probe_mlps(
        probe_pos, sample_xy, mlp_target_weights,
        hidden=mlp_hidden, n_hidden=mlp_layers,
        n_freqs=mlp_freqs, fourier_sigma=3.5,
        weight_decay=1e-4,
        steps=4000, lr=0.02,
        probe_masks=probe_masks,
        smooth_k=0,
    )
    mlp_field, W_mlp = reconstruct_mlp_field(
        res, probe_pos, probe_sh, mlps, omega, scene.size,
        mode="absolute",
        normalize=True,
        support_half=half_box,
    )
    err_mlp = mlp_field - gt_field
    mse_mlp = float(np.mean(err_mlp**2))
    print(f"MSE MLP 重建:    {mse_mlp:.6f}")
    print(
        f"  mlp_field stats: min={mlp_field.min():.3f} "
        f"max={mlp_field.max():.3f} mean={mlp_field.mean():.3f} "
        f"gt min/max/mean = {gt_field.min():.3f}/{gt_field.max():.3f}/{gt_field.mean():.3f}"
    )
    print(
        f"  W per-probe range: "
        + " ".join(
            f"#{p}[{W_mlp[..., p].min():.2f},{W_mlp[..., p].max():.2f}]"
            for p in range(W_mlp.shape[-1])
        )
    )

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    from matplotlib.colors import PowerNorm

    sample_artists: list = []

    def imshow(ax, data, title, vmin=None, vmax=None, gamma=None,
               show_samples_default: bool = False):
        kw = dict(
            origin="lower",
            extent=[0, 1, 0, 1],
            cmap="inferno",
            aspect="equal",
        )
        if gamma is not None and vmin is not None and vmax is not None:
            kw["norm"] = PowerNorm(gamma=gamma, vmin=vmin, vmax=vmax)
        else:
            kw["vmin"] = vmin
            kw["vmax"] = vmax
        im = ax.imshow(data, **kw)
        (artist,) = ax.plot(
            sample_xy[:, 0], sample_xy[:, 1],
            ".", color="cyan", ms=2.0, alpha=0.55,
        )
        artist.set_visible(show_samples_default)
        sample_artists.append(artist)
        ax.set_title(title)
        plt.colorbar(im, ax=ax, fraction=0.046)
        # 墙体: 实线 + 端点 marker
        for w in scene.walls or []:
            ax.plot([w.x0, w.x0], [w.y0, w.y1],
                    color="#00FFFF", lw=3, alpha=0.95,
                    solid_capstyle="round")
            ax.plot([w.x0, w.x0], [w.y0, w.y1],
                    "s", color="#00FFFF", ms=6, mec="black", mew=0.6)
        # 自动检测洞口 (相邻两段墙之间的 y gap, 同一 x), 黄色虚线
        wlist = scene.walls or []
        wlist_sorted = sorted(wlist, key=lambda w: (w.x0, w.y0))
        for i in range(len(wlist_sorted) - 1):
            w0, w1 = wlist_sorted[i], wlist_sorted[i + 1]
            if abs(w0.x0 - w1.x0) < 1e-6 and w1.y0 > w0.y1 + 1e-4:
                ax.plot([w0.x0, w0.x0], [w0.y1, w1.y0],
                        "y--", lw=2.0, alpha=0.9)
        # Probe 位置
        for pp in probe_pos:
            ax.plot(pp[0], pp[1], "wo", ms=3, mec="k", mew=0.4)
        # 光源 (圆 + 中心叉)
        for lt in scene.lights:
            if lt.radius > 0:
                ax.add_patch(
                    plt.Circle(
                        (lt.pos[0], lt.pos[1]),
                        lt.radius,
                        fill=False,
                        edgecolor="lime",
                        linewidth=1.0,
                    )
                )
            ax.plot(
                lt.pos[0], lt.pos[1],
                marker="x", color="lime", ms=5, mew=1.0,
            )
        ax.set_xlim(0, scene.size)
        ax.set_ylim(0, scene.size)
        return im

    vmax = float(max(gt_field.max(), 1e-8))
    in_feat = 4 * mlp_freqs if mlp_freqs > 0 else 2
    arch_str = (
        f"{in_feat}" + ("→" + str(mlp_hidden)) * mlp_layers + "→1"
    )
    # 新布局 (2x3):
    #   (0,0) GT          (0,1) Bilinear     (0,2) MLP
    #   (1,0) Optimized   (1,1) Err Bilinear (1,2) Err MLP
    # 改用"理论权重 (step 0 = trilinear × visibility, 无 MLP)"作为目标
    # 这是 PPT 风格 W 函数 + probe SH 直接渲染的上限, MLP 学到的就是它
    imshow(axes[0, 0], diff_field,
           L("理论权重 (step 0, 无扩散)",
             "Theoretical W (step 0, no diffusion)"),
           0, vmax, gamma=0.5)
    imshow(axes[0, 1], naive_field, L("双线性 (易漏光)", "Bilinear (leak)"),
           0, vmax, gamma=0.5)
    imshow(
        axes[0, 2], mlp_field,
        L(
            f"MLP Φ_p ({mlp_hidden}-wide, {mlp_layers} 隐层, "
            f"Fourier×{mlp_freqs})",
            f"MLP Φ_p ({mlp_hidden}-wide, {mlp_layers} hidden, "
            f"Fourier×{mlp_freqs})",
        ),
        0, vmax, gamma=0.5,
    )
    imshow(axes[1, 0], opt_field,
           L("优化权重 Φ_p (理论下限)", "Optimized Φ_p (lower bound)"),
           0, vmax, gamma=0.5)

    # 每 probe 的训练子集着色显示 (默认全部隐藏, 由按钮控制)
    n_probes = probe_pos.shape[0]
    probe_colors = plt.cm.tab10(np.arange(n_probes) % 10)
    probe_sample_artists: list = []
    probe_highlight_artists: list = []
    probe_box_artists: list = []
    for p in range(n_probes):
        mask = probe_masks[p]
        (artist_pts,) = axes[0, 2].plot(
            sample_xy[mask, 0], sample_xy[mask, 1],
            ".", color=probe_colors[p], ms=3.5, alpha=0.85,
            mec="black", mew=0.2,
        )
        artist_pts.set_visible(False)
        probe_sample_artists.append(artist_pts)
        (hl,) = axes[0, 2].plot(
            probe_pos[p][0], probe_pos[p][1],
            marker="*", color=probe_colors[p], ms=18,
            mec="black", mew=1.0,
        )
        hl.set_visible(False)
        probe_highlight_artists.append(hl)
        box = plt.Rectangle(
            (probe_pos[p, 0] - half_box, probe_pos[p, 1] - half_box),
            2 * half_box, 2 * half_box,
            fill=False, edgecolor=probe_colors[p], linewidth=1.5,
        )
        box.set_visible(False)
        axes[0, 2].add_patch(box)
        probe_box_artists.append(box)
    # add_patch 会触发 autoscale, 重新锁回 [0, size]² 避免出现白边
    axes[0, 2].set_xlim(0, scene.size)
    axes[0, 2].set_ylim(0, scene.size)

    err_max = float(
        np.percentile(
            np.abs(np.r_[err_naive.ravel(), err_mlp.ravel()]), 99,
        )
    )
    imshow(axes[1, 1], err_naive, L("误差: 双线性", "Err: Bilinear"),
           -err_max, err_max)
    imshow(axes[1, 2], err_mlp, L("误差: MLP", "Err: MLP"),
           -err_max, err_max)

    # 信息汇总放到 fig 标题
    fig.suptitle(
        L(
            f"NLG 2D demo  |  probe {n_probes} 个  |  MLP {arch_str}  |  "
            f"MSE: 双线性={mse_naive:.4f}  SLSQP={mse_opt:.4f}  "
            f"无扩散(step0)={mse_diff:.4f}  MLP={mse_mlp:.4f}",
            f"NLG 2D demo  |  {n_probes} probes  |  MLP {arch_str}  |  "
            f"MSE: bilinear={mse_naive:.4f}  SLSQP={mse_opt:.4f}  "
            f"no-diffusion(step0)={mse_diff:.4f}  MLP={mse_mlp:.4f}",
        ),
        fontsize=12, y=0.995,
    )
    fig.subplots_adjust(
        left=0.04, right=0.98, top=0.93, bottom=0.18,
        wspace=0.20, hspace=0.30,
    )

    y_cut = 0.5
    j_cut = int(np.argmin(np.abs(ys - y_cut)))
    axes_profile = fig.add_axes([0.08, 0.02, 0.84, 0.12])
    axes_profile.plot(xs, gt_field[j_cut], "k-", label="GT", lw=2)
    axes_profile.plot(xs, naive_field[j_cut], "r--", label=L("双线性", "Bilinear"))
    axes_profile.plot(xs, opt_field[j_cut], "g-", label=L("优化权重", "Optimized"))
    axes_profile.plot(xs, mlp_field[j_cut], "b-", label=L("MLP", "MLP"))
    for w in scene.walls or []:
        axes_profile.axvline(w.x0, color="cyan", alpha=0.5)
    axes_profile.set_xlabel("x @ y=0.5")
    axes_profile.legend(loc="upper right", ncol=4, fontsize=8)
    axes_profile.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0.08, 1, 0.94])

    # 训练采样点 debug 开关 (三态: 仅Φ_p / 全部 / 隐藏)
    from matplotlib.widgets import Button

    # imshow 调用顺序: GT, Bilinear, MLP, Optimized, ErrBilinear, ErrMLP
    n_art = len(sample_artists)
    only_phi = [False, False, True, True] + [False] * max(0, n_art - 4)
    only_phi = only_phi[:n_art]
    STATES = [
        (L("采样: 隐藏", "Samples: hidden"), [False] * n_art),
        (L("采样: 仅 Φ_p 图", "Samples: Φ_p only"), only_phi),
        (L("采样: 全部图", "Samples: all"), [True] * n_art),
    ]
    state_idx = [0]

    def _apply_state():
        label, mask = STATES[state_idx[0]]
        for a, v in zip(sample_artists, mask):
            a.set_visible(v)
        btn.label.set_text(label)
        fig.canvas.draw_idle()

    btn_ax = fig.add_axes([0.68, 0.955, 0.14, 0.035])
    btn = Button(btn_ax, STATES[0][0])

    def _on_toggle(_event):
        state_idx[0] = (state_idx[0] + 1) % len(STATES)
        _apply_state()

    btn.on_clicked(_on_toggle)
    _apply_state()

    # 第二个按钮: 循环展示每个 probe 的训练子集
    probe_dbg_idx = [-1]  # -1 = 全部隐藏, 0..n_probes-1 = 仅该 probe, n_probes = 全部

    def _apply_probe_state():
        idx = probe_dbg_idx[0]
        for p in range(n_probes):
            show = (idx == n_probes) or (idx == p)
            probe_sample_artists[p].set_visible(show)
            probe_highlight_artists[p].set_visible(show)
            probe_box_artists[p].set_visible(show)
        if idx == -1:
            btn_probe.label.set_text(L("Probe 子集: 隐藏", "Probe subset: hidden"))
        elif idx == n_probes:
            btn_probe.label.set_text(L("Probe 子集: 全部", "Probe subset: all"))
        else:
            btn_probe.label.set_text(
                L(f"Probe 子集: #{idx}", f"Probe subset: #{idx}")
            )
        fig.canvas.draw_idle()

    btn_probe_ax = fig.add_axes([0.83, 0.955, 0.16, 0.035])
    btn_probe = Button(btn_probe_ax, L("Probe 子集: 隐藏", "Probe subset: hidden"))

    def _on_probe_toggle(_event):
        # 循环: -1 → 0 → 1 → ... → n_probes-1 → n_probes(全部) → -1
        probe_dbg_idx[0] = probe_dbg_idx[0] + 1
        if probe_dbg_idx[0] > n_probes:
            probe_dbg_idx[0] = -1
        _apply_probe_state()

    btn_probe.on_clicked(_on_probe_toggle)
    _apply_probe_state()

    # ====================================================================
    # 调试窗口: 逐 probe 权重对比 (GT W vs MLP W vs diff)
    # ====================================================================
    print("\n计算 GT 权重场 (K-IDW 插值, k=4) ...")
    xs_dbg = np.linspace(0, scene.size, res)
    ys_dbg = np.linspace(0, scene.size, res)
    X_dbg, Y_dbg = np.meshgrid(xs_dbg, ys_dbg)
    P_dbg = np.stack([X_dbg.ravel(), Y_dbg.ravel()], axis=1)
    # 注: MLP 实际监督目标是 step 0 (无扩散) 权重, fig2 GT 直接用它
    opt_W_field = kidw_interpolate_weights(
        P_dbg, sample_xy, mlp_target_weights, k=4
    ).reshape(res, res, n_probes)
    print(
        f"  opt_W_field shape: {opt_W_field.shape}, "
        f"range: [{opt_W_field.min():.3f}, {opt_W_field.max():.3f}]"
    )

    # === 诊断: 解耦 "MLP 拟合误差" / "归一化" / "IDW 插值" / "probe 亮度放大" ===
    probe_vals = np.array([eval_sh(probe_sh[p], omega)
                            for p in range(n_probes)])
    # (A) GT-W (IDW) 直接重建光照, 不经过 MLP 也不归一化
    gt_W_field_recon = (opt_W_field @ probe_vals)
    mse_gtW_raw = float(np.mean((gt_W_field_recon - gt_field) ** 2))
    # (B) GT-W 归一化后重建
    gt_W_sum = opt_W_field.sum(axis=-1, keepdims=True)
    gt_W_norm = np.where(gt_W_sum > 1e-6,
                         opt_W_field / np.maximum(gt_W_sum, 1e-8), 0.0)
    gt_W_field_recon_norm = (gt_W_norm @ probe_vals)
    mse_gtW_norm = float(np.mean((gt_W_field_recon_norm - gt_field) ** 2))
    # (C) MLP-W 拟合 GT-W 的逐元素 MSE (W 空间)
    w_mse = float(np.mean((W_mlp - opt_W_field) ** 2))
    # (D) MLP-W 重建光照 (已归一化, =mse_mlp)
    print("\n=== 诊断: 误差链分解 (target = step 0 权重, 无扩散) ===")
    print(f"  权重空间: |MLP-W - GT-W|² 平均 = {w_mse:.6f}  "
          f"(RMSE = {np.sqrt(w_mse):.4f})")
    print(f"  光照空间:")
    print(f"    (A) GT-W (step0+IDW) 直接重建, 不归一化 = {mse_gtW_raw:.4f}")
    print(f"    (B) GT-W (step0+IDW) 归一化后重建      = {mse_gtW_norm:.4f}")
    print(f"    (C) MLP-W 归一化后重建 (= MSE_MLP)     = {mse_mlp:.4f}")
    print(f"    (D) SLSQP 优化权重 IDW 重建 (旧下限)   = {mse_opt:.4f}")
    print(f"    (E) 未扩散权重 IDW 重建                = {mse_diff:.4f}")

    fig2, ax_dbg = plt.subplots(1, 3, figsize=(15, 5.2))
    fig2.suptitle(
        L("逐 probe 权重对比 (GT = step 0 权重, 无扩散; 按按钮切换 probe)",
          "Per-probe weight comparison (GT = step 0 weights, "
          "NO diffusion; use buttons)")
    )
    probe_idx = [0]

    def _draw_probe(p: int) -> None:
        for a in ax_dbg:
            a.clear()
        ax_dbg[0].imshow(
            opt_W_field[..., p], origin="lower", extent=[0, 1, 0, 1],
            cmap="viridis", vmin=0.0, vmax=1.0, aspect="equal",
        )
        ax_dbg[0].set_title(
            L(f"GT 权重 W_{p}(x) (IDW)", f"GT W_{p}(x) (IDW)")
        )
        ax_dbg[1].imshow(
            W_mlp[..., p], origin="lower", extent=[0, 1, 0, 1],
            cmap="viridis", vmin=0.0, vmax=1.0, aspect="equal",
        )
        ax_dbg[1].set_title(
            L(f"MLP 权重 W_{p}(x)", f"MLP W_{p}(x)")
        )
        diff = W_mlp[..., p] - opt_W_field[..., p]
        vm = float(np.max(np.abs(diff))) or 0.1
        ax_dbg[2].imshow(
            diff, origin="lower", extent=[0, 1, 0, 1],
            cmap="bwr", vmin=-vm, vmax=vm, aspect="equal",
        )
        rmse = float(np.sqrt(np.mean(diff * diff)))
        ax_dbg[2].set_title(
            L(f"MLP - GT (RMSE={rmse:.3f})",
              f"MLP - GT (RMSE={rmse:.3f})")
        )
        for a in ax_dbg:
            a.plot(probe_pos[:, 0], probe_pos[:, 1],
                   "wo", ms=5, mec="black", mew=0.6)
            a.plot(probe_pos[p, 0], probe_pos[p, 1],
                   "*", color="lime", ms=18, mec="black", mew=0.8)
            for w in scene.walls or []:
                a.plot([w.x0, w.x0], [w.y0, w.y1],
                       "c-", lw=2, alpha=0.8)
            a.set_xlim(0, scene.size)
            a.set_ylim(0, scene.size)
        fig2.canvas.draw_idle()

    fig2.subplots_adjust(bottom=0.16, top=0.90)
    btn_prev_ax = fig2.add_axes([0.32, 0.03, 0.12, 0.06])
    btn_next_ax = fig2.add_axes([0.56, 0.03, 0.12, 0.06])
    btn_prev = Button(btn_prev_ax, L("← 上一个", "← Prev"))
    btn_next = Button(btn_next_ax, L("下一个 →", "Next →"))

    def _on_prev(_e):
        probe_idx[0] = (probe_idx[0] - 1) % n_probes
        _draw_probe(probe_idx[0])

    def _on_next(_e):
        probe_idx[0] = (probe_idx[0] + 1) % n_probes
        _draw_probe(probe_idx[0])

    btn_prev.on_clicked(_on_prev)
    btn_next.on_clicked(_on_next)
    _draw_probe(0)

    out = "/Users/haiaimi/Dev_repo/AI_Learning/neural_lightgrid_2d/result.png"
    out_dbg = "/Users/haiaimi/Dev_repo/AI_Learning/neural_lightgrid_2d/result_probe.png"
    backend = matplotlib.get_backend().lower()
    if backend == "agg":
        fig.savefig(out, dpi=150)
        fig2.savefig(out_dbg, dpi=150)
        print(f"无可用窗口 backend，已保存图片: {out}, {out_dbg}")
    else:
        fig.savefig(out, dpi=150)
        fig2.savefig(out_dbg, dpi=150)
        print(f"已保存: {out} / {out_dbg}（关窗退出）")
        plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="2D NLG 漏光对比")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--res", type=int, default=120, help="可视化分辨率")
    parser.add_argument(
        "--num-samples", type=int, default=8000,
        help="随机训练采样点数量",
    )
    args = parser.parse_args()
    run_demo(seed=args.seed, res=args.res, num_samples=args.num_samples)


if __name__ == "__main__":
    main()
