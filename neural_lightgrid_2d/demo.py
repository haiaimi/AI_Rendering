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
import sys
import importlib
import matplotlib

import numpy as np
from scipy.optimize import minimize


for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _pick_interactive_backend() -> None:
    """优先选可弹窗的 backend；都不行就退回 Agg + 保存图片

    注意：matplotlib.use(be) 是惰性的，即使后端模块根本无法加载也不会立刻报错，
    所以这里先 import 后端模块以确认可用，再调用 matplotlib.use。"""
    backend_modules = {
        "MacOSX": "matplotlib.backends.backend_macosx",
        "QtAgg": "matplotlib.backends.backend_qtagg",
        "Qt5Agg": "matplotlib.backends.backend_qt5agg",
        "TkAgg": "matplotlib.backends.backend_tkagg",
    }
    candidates = []
    if sys.platform == "darwin":
        candidates.append("MacOSX")
    candidates += ["QtAgg", "Qt5Agg", "TkAgg"]

    for be in candidates:
        try:
            importlib.import_module(backend_modules[be])
            matplotlib.use(be, force=True)
            return
        except Exception:
            continue
    matplotlib.use("Agg", force=True)


_pick_interactive_backend()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as _fm  # noqa: E402


def _setup_cjk_font() -> bool:
    """注册 macOS / Windows / Linux 常见中文字体，成功返回 True"""
    win_fonts_dir = os.environ.get("WINDIR", r"C:\Windows")
    win_fonts_dir = os.path.join(win_fonts_dir, "Fonts")
    candidates_paths = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        os.path.join(win_fonts_dir, "msyh.ttc"),
        os.path.join(win_fonts_dir, "msyhbd.ttc"),
        os.path.join(win_fonts_dir, "simhei.ttf"),
        os.path.join(win_fonts_dir, "simsun.ttc"),
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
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
        "Microsoft YaHei",
        "Microsoft YaHei UI",
        "SimHei",
        "SimSun",
        "Noto Sans CJK SC",
        "WenQuanYi Micro Hei",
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


def _init_adam_state(layers: list[dict]) -> list[dict]:
    """为每个层分配 Adam 的一/二阶动量 buffer (m, v) 和时间步 t。"""
    return [
        {
            "mW": np.zeros_like(ly["W"]), "vW": np.zeros_like(ly["W"]),
            "mb": np.zeros_like(ly["b"]), "vb": np.zeros_like(ly["b"]),
        }
        for ly in layers
    ]


def _mlp_apply_grads_adam(
    layers: list[dict],
    grads: list[tuple],
    state: list[dict],
    cur_lr: float,
    t: int,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
) -> None:
    """Adam 优化器: W -= lr · m̂ / (√v̂ + ε), 带偏差校正。
    weight_decay 走 AdamW 风格 (decoupled), 不混进梯度。
    """
    bc1 = 1.0 - beta1 ** t
    bc2 = 1.0 - beta2 ** t
    for ly, (dW, db), st in zip(layers, grads, state):
        # 一阶 / 二阶动量更新
        st["mW"] = beta1 * st["mW"] + (1.0 - beta1) * dW
        st["vW"] = beta2 * st["vW"] + (1.0 - beta2) * (dW * dW)
        st["mb"] = beta1 * st["mb"] + (1.0 - beta1) * db
        st["vb"] = beta2 * st["vb"] + (1.0 - beta2) * (db * db)
        # 偏差校正
        mW_hat = st["mW"] / bc1
        vW_hat = st["vW"] / bc2
        mb_hat = st["mb"] / bc1
        vb_hat = st["vb"] / bc2
        # 参数更新
        ly["W"] -= cur_lr * (
            mW_hat / (np.sqrt(vW_hat) + eps)
            + weight_decay * ly["W"]  # AdamW: decoupled wd
        )
        ly["b"] -= cur_lr * mb_hat / (np.sqrt(vb_hat) + eps)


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


# ---------------------------------------------------------------------------
# Probe SH 数据压缩 (与 Φ_p 权重 MLP 互相独立; 这里压缩的是 L_p 而非 Φ_p)
#
# 想法: 训练一个 MLP, 输入 probe 位置 (2D), 输出该 probe 的 SH 系数 (5D)。
# Runtime 只需要在 P 个 probe 位置处评估, 不要求 probe 之间是什么样子。
# 训完用还原的 SH 数组覆盖原始 probe_sh, 下游渲染 0 改动。
#
# 2D demo 里 9 probe × 5 系数 = 45 floats, 任何 MLP 都比它大;
# 把 grid_n 调到 10+ 才能看到真正的压缩比 (>1×)。
# ---------------------------------------------------------------------------


def count_mlp_params(layers: list[dict]) -> int:
    """累计 MLP 全部权重 + 偏置数。"""
    return sum(ly["W"].size + ly["b"].size for ly in layers)


def train_probe_sh_mlp(
    probe_pos: np.ndarray,
    probe_sh: np.ndarray,
    hidden: int = 16,
    n_hidden: int = 2,
    n_freqs: int = 4,
    fourier_sigma: float = 2.5,
    weight_decay: float = 0.0,
    steps: int = 4000,
    lr: float | None = None,
    seed: int = 0,
    optimizer: str = "adam",
    normalize_sh: bool = True,
) -> dict:
    """用一个小 MLP 拟合 probe 位置 → probe SH 系数 的映射。

    输入  : probe_pos (P, 2)
    输出  : probe_sh  (P, D)   D 通常 = SH_BASIS_COUNT = 5
    目标  : MSE(MLP(pos), target_sh) → 0  (希望直接 overfit)

    技巧 (针对过拟合任务):
      - optimizer="adam" : Adam 自适应 lr + 动量, 比 SGD 快 5-10×
      - normalize_sh=True: SH 各通道 (mean, std) 归一化, 解决系数量级
        差异主导优化的问题 (DC ~ 1-3 vs 高阶 ~ 0.1)
      - weight_decay=0   : overfit 模式不要正则
      - cosine LR        : 比 step 衰减收敛更深
    """
    rng = np.random.default_rng(seed)
    freqs = _make_fourier_freqs(n_freqs, fourier_sigma)
    X = probe_pos.astype(np.float64)
    if n_freqs > 0:
        X_enc = _fourier_encode(X, freqs)
        in_dim = 4 * n_freqs
    else:
        X_enc = X
        in_dim = X.shape[1]
    out_dim = int(probe_sh.shape[1])
    layers = _init_mlp(in_dim, hidden, out_dim, n_hidden, rng)

    # ---- per-channel 归一化 ----
    # 让每个 SH 通道方差 ≈ 1, 优化器对各通道一视同仁
    y_raw = probe_sh.astype(np.float64)
    if normalize_sh:
        y_mean = y_raw.mean(axis=0, keepdims=True)  # (1, D)
        y_std = y_raw.std(axis=0, keepdims=True) + 1e-6
        y = (y_raw - y_mean) / y_std
    else:
        y_mean = np.zeros((1, out_dim))
        y_std = np.ones((1, out_dim))
        y = y_raw
    N = max(1, len(y))

    # Adam 推荐 lr 0.005, SGD 0.02
    if lr is None:
        lr = 0.005 if optimizer == "adam" else 0.02

    adam_state = _init_adam_state(layers) if optimizer == "adam" else None

    loss = float("inf")
    loss_raw = float("inf")
    for step in range(steps):
        # cosine LR 退火: 从 lr 平滑退到 lr·0.01
        progress = step / max(1, steps - 1)
        cur_lr = lr * (0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * progress)))

        out, zs, acts = _mlp_forward(layers, X_enc)
        err = out - y
        loss = float(np.mean(err * err))  # 归一化空间的 MSE
        # 还原到原空间的 MSE, 用于日志和早停
        out_raw = out * y_std + y_mean
        err_raw = out_raw - y_raw
        loss_raw = float(np.mean(err_raw * err_raw))
        if loss_raw < 1e-12:
            break
        grads = _mlp_backward(layers, zs, acts, 2 * err / N)
        if optimizer == "adam":
            _mlp_apply_grads_adam(
                layers, grads, adam_state, cur_lr, t=step + 1,
                weight_decay=weight_decay,
            )
        else:
            _mlp_apply_grads(
                layers, grads, cur_lr, weight_decay=weight_decay,
            )

    return {
        "layers": layers,
        "loss": loss_raw,  # 报告原空间 MSE, 跟 RMSE 一致
        "fourier_freqs": freqs,
        "out_dim": out_dim,
        "y_mean": y_mean,
        "y_std": y_std,
        "optimizer": optimizer,
        "normalize_sh": normalize_sh,
    }


def eval_probe_sh_mlp_batch(
    params: dict, positions: np.ndarray
) -> np.ndarray:
    """批量评估: (N, 2) → (N, D) 的 SH 系数。
    如果训练时做了 per-channel 归一化, 这里反归一化回原始尺度。
    """
    Xe = _maybe_encode(params, positions.astype(np.float64))
    out, _, _ = _mlp_forward(params["layers"], Xe)
    y_mean = params.get("y_mean")
    y_std = params.get("y_std")
    if y_mean is not None and y_std is not None:
        out = out * y_std + y_mean
    return out


# ---------- Probe SH: MBD (Moving Basis Decomposition) -----------------
# Brick 版: 每 brick_n×brick_n 个 probe 为一个 brick, 在 brick 内 SVD 找局部基
#   SH(x) ≈ Σ_k w_k · basis_k + mean_b     (x 属于 brick b)
#   basis_k  : 该 brick 内的 K 个 SH 模式 (局部 SVD)
#   w_k      : 每个 probe 一组权重 (只在 probe 位置存/取)


def _pos_to_probe_index(
    pos: np.ndarray, grid_n: int, margin: float, size: float,
) -> int:
    """2D 坐标 → probe 网格线性下标 (row-major, 与 make_probe_grid 一致)"""
    xs = np.linspace(margin, size - margin, grid_n)
    ys = np.linspace(margin, size - margin, grid_n)
    if grid_n > 1:
        ix = int(np.round((pos[0] - xs[0]) / (xs[1] - xs[0])))
        iy = int(np.round((pos[1] - ys[0]) / (ys[1] - ys[0])))
    else:
        ix = iy = 0
    ix = int(np.clip(ix, 0, grid_n - 1))
    iy = int(np.clip(iy, 0, grid_n - 1))
    return iy * grid_n + ix


def count_mbd_params(params: dict) -> int:
    """Brick MBD 存储量 = Σ_brick (K·D + n_probe·K + D)"""
    total = 0
    D = params["D"]
    for b in params["bricks"]:
        K = b["rank"]
        n = len(b["indices"])
        total += K * D + n * K + D
    return total


def _mbd_rank_from_svd(S: np.ndarray, rank: int | None, n: int, D: int) -> int:
    if rank is None or rank <= 0:
        var_cum = np.cumsum(S ** 2) / (np.sum(S ** 2) + 1e-12)
        K = int(np.searchsorted(var_cum, 0.999) + 1)
    else:
        K = rank
    return max(1, min(K, min(n, D, len(S))))


def compress_probe_sh_mbd(
    probe_pos: np.ndarray,
    probe_sh: np.ndarray,
    grid_n: int,
    margin: float,
    size: float,
    rank: int | None = None,
    brick_n: int = 4,
) -> dict:
    """Brick MBD: 按 brick_n×brick_n probe 分块, 每块内 SVD 提取局部基。

    每个 brick 存:
      - basis  (K, D)   局部 SH 模式
      - weights (n, K)  每个 probe 在该基下的系数
      - mean   (1, D)   brick 内均值
    runtime 只在 probe 位置查表还原 (不做 brick 间插值)。
    """
    Y = probe_sh.astype(np.float64)
    P, D = Y.shape
    brick_n = max(1, int(brick_n))
    n_bricks_side = (grid_n + brick_n - 1) // brick_n

    bricks: list[dict] = []
    probe_map: list[tuple[int, int] | None] = [None] * P
    recon = np.zeros_like(Y)

    for bi in range(n_bricks_side):
        for bj in range(n_bricks_side):
            i0 = bi * brick_n
            i1 = min((bi + 1) * brick_n, grid_n)
            j0 = bj * brick_n
            j1 = min((bj + 1) * brick_n, grid_n)
            indices: list[int] = []
            for iy in range(j0, j1):
                for ix in range(i0, i1):
                    indices.append(iy * grid_n + ix)
            if not indices:
                continue
            idx_arr = np.array(indices, dtype=int)
            Y_b = Y[idx_arr]
            n_b = len(idx_arr)
            y_mean_b = Y_b.mean(axis=0, keepdims=True)
            Y_c = Y_b - y_mean_b

            U, S, Vt = np.linalg.svd(Y_c, full_matrices=False)
            K = _mbd_rank_from_svd(S, rank, n_b, D)
            basis_b = Vt[:K, :]                   # (K, D)  奇异向量
            weights_b = U[:, :K] * S[:K]          # (n_b, K)  系数 × σ
            recon_b = weights_b @ basis_b + y_mean_b
            recon[idx_arr] = recon_b

            brick_idx = len(bricks)
            bricks.append({
                "indices": idx_arr,
                "basis": basis_b,
                "mean": y_mean_b,
                "weights": weights_b,
                "rank": K,
                "i0": i0, "j0": j0, "i1": i1, "j1": j1,
            })
            for local_i, gidx in enumerate(idx_arr):
                probe_map[gidx] = (brick_idx, local_i)

    mse = float(np.mean((recon - Y) ** 2))
    ranks = [b["rank"] for b in bricks]
    return {
        "mode": "brick",
        "brick_n": brick_n,
        "grid_n": grid_n,
        "margin": margin,
        "size": size,
        "D": D,
        "bricks": bricks,
        "probe_map": probe_map,
        "rank": max(ranks) if ranks else 1,
        "rank_min": min(ranks) if ranks else 1,
        "n_bricks": len(bricks),
        "loss": mse,
    }


def eval_probe_sh_mbd_batch(
    params: dict, positions: np.ndarray
) -> np.ndarray:
    """批量评估 Brick MBD: (N, 2) → (N, D)"""
    bricks = params["bricks"]
    probe_map = params["probe_map"]
    grid_n = params["grid_n"]
    margin = params["margin"]
    size = params["size"]
    D = params["D"]
    out = np.zeros((len(positions), D), dtype=np.float64)
    for i, pos in enumerate(positions.astype(np.float64)):
        gidx = _pos_to_probe_index(pos, grid_n, margin, size)
        entry = probe_map[gidx]
        if entry is None:
            continue
        brick_idx, local_i = entry
        b = bricks[brick_idx]
        out[i] = b["weights"][local_i] @ b["basis"] + b["mean"]
    return out


def _log_probe_compress_stats(
    label: str,
    probe_sh: np.ndarray,
    probe_sh_recon: np.ndarray,
    n_stored: int,
) -> dict:
    """打印并返回压缩统计 dict"""
    orig_floats = int(probe_sh.size)
    orig_bytes = orig_floats * 4
    stored_bytes = n_stored * 4
    ratio = orig_bytes / stored_bytes if stored_bytes > 0 else 0.0
    per_probe_rmse = np.sqrt(
        np.mean((probe_sh_recon - probe_sh) ** 2, axis=1)
    )
    max_abs = float(np.max(np.abs(probe_sh_recon - probe_sh)))
    mse = float(np.mean((probe_sh_recon - probe_sh) ** 2))
    print(
        f"  原始 SH: {probe_sh.shape[0]} probes × "
        f"{probe_sh.shape[1]} 系数 = {orig_floats} floats "
        f"({orig_bytes} B @ float32)"
    )
    print(
        f"  {label} 存储: {n_stored} floats ({stored_bytes} B @ float32)"
    )
    if ratio >= 1.0:
        print(f"  压缩比: {ratio:.2f}× (压缩成功)")
    else:
        print(
            f"  压缩比: {ratio:.2f}×  "
            f"⚠ 实际是膨胀 {1.0/ratio:.1f}×"
        )
    print(
        f"  最终拟合 MSE: {mse:.3e}  RMSE: {np.sqrt(mse):.4f}  "
        f"max |err|: {max_abs:.4f}"
    )
    print(
        f"  per-probe RMSE (前 {min(8, len(per_probe_rmse))} 个): "
        + " ".join(f"{r:.3f}" for r in per_probe_rmse[:8])
    )
    return {
        "ratio": ratio,
        "params": n_stored,
        "orig_bytes": orig_bytes,
        "stored_bytes": stored_bytes,
        "rmse": float(np.sqrt(mse)),
        "max_abs": max_abs,
    }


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
    grid_n: int = 8,
    probe_compress: str = "none",
    probe_mlp_hidden: int = 16,
    probe_mlp_layers: int = 2,
    probe_mlp_freqs: int = 4,
    probe_mlp_steps: int = 4000,
    probe_mlp_optimizer: str = "adam",
    probe_mlp_normalize: bool = True,
    probe_mbd_rank: int = 0,
    probe_mbd_brick_n: int = 4,
    mlp_steps: int = 4000,
    skip_slsqp: bool = False,
    bilinear_only: bool = False,
) -> None:
    rng = np.random.default_rng(seed)
    scene = Scene2D(
        walls=[
            # 中间一面竖墙, 中间留洞 y∈[0.40, 0.60]
            # 3×3 grid (margin=0.1, 间距=0.4) → probe x = 0.1 / 0.5 / 0.9;
            # 墙 x=0.614 落在 probe x=0.5 与 x=0.9 这两列之间, 离 0.5 列约 0.11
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

    margin = 0.1
    probe_pos = make_probe_grid(grid_n, margin, scene.size)
    probe_sh = bake_probes(scene, probe_pos)

    # ====================================================================
    # Probe SH 数据压缩 (可选): 训练 MLP 拟合 pos → SH。
    # 注意: 这压缩的是 L_p (probe 自身的 radiance SH), 跟 Φ_p 权重函数 MLP
    # 是完全独立的事; runtime 也只在 probe 位置处评估这个网络。
    #
    # 这里同时保留原始 probe_sh 和压缩后的 probe_sh_comp:
    #   - 主图 (fig1) 继续用原始 SH 渲染 (作为参考)
    #   - 压缩开启时另开 fig3 做"原始 vs 压缩"对比, 直观看压缩造成的误差
    # ====================================================================
    # bilinear_only 模式必须开 compression, 否则没有"压缩后效果"可比
    if bilinear_only and probe_compress == "none":
        print(
            "[bilinear-only] probe_compress 自动改为 'both' "
            "(MLP + MBD 对比)"
        )
        probe_compress = "both"

    use_mlp = probe_compress in ("mlp", "both")
    use_mbd = probe_compress in ("mbd", "both")

    probe_sh_compress_info: dict = {"mode": probe_compress}
    probe_sh_comp_mlp: np.ndarray | None = None
    probe_sh_comp_mbd: np.ndarray | None = None
    info_mlp: dict | None = None
    info_mbd: dict | None = None

    if use_mlp:
        print(
            f"\n[Probe SH 压缩 · MLP] "
            f"hidden={probe_mlp_hidden}, layers={probe_mlp_layers}, "
            f"freqs={probe_mlp_freqs}, steps={probe_mlp_steps}, "
            f"opt={probe_mlp_optimizer}, normalize={probe_mlp_normalize}"
        )
        sh_mlp = train_probe_sh_mlp(
            probe_pos, probe_sh,
            hidden=probe_mlp_hidden,
            n_hidden=probe_mlp_layers,
            n_freqs=probe_mlp_freqs,
            steps=probe_mlp_steps,
            seed=seed,
            optimizer=probe_mlp_optimizer,
            normalize_sh=probe_mlp_normalize,
        )
        probe_sh_comp_mlp = eval_probe_sh_mlp_batch(sh_mlp, probe_pos)
        info_mlp = _log_probe_compress_stats(
            "MLP", probe_sh, probe_sh_comp_mlp,
            count_mlp_params(sh_mlp["layers"]),
        )
        probe_sh_compress_info["mlp"] = info_mlp

    if use_mbd:
        rank = probe_mbd_rank if probe_mbd_rank > 0 else None
        print(
            f"\n[Probe SH 压缩 · MBD brick] "
            f"brick={probe_mbd_brick_n}×{probe_mbd_brick_n}, "
            f"rank={rank or 'auto'}"
        )
        sh_mbd = compress_probe_sh_mbd(
            probe_pos, probe_sh, grid_n, margin, scene.size,
            rank=rank, brick_n=probe_mbd_brick_n,
        )
        probe_sh_comp_mbd = eval_probe_sh_mbd_batch(sh_mbd, probe_pos)
        mbd_params = count_mbd_params(sh_mbd)
        print(
            f"  {sh_mbd['n_bricks']} bricks, "
            f"rank K={sh_mbd['rank_min']}~{sh_mbd['rank']}"
        )
        info_mbd = _log_probe_compress_stats(
            "MBD", probe_sh, probe_sh_comp_mbd, mbd_params,
        )
        probe_sh_compress_info["mbd"] = info_mbd

    # 向后兼容: probe_sh_comp 指向 MLP (若存在)
    probe_sh_comp = probe_sh_comp_mlp
    if use_mlp and use_mbd:
        print("\n  → 原始 probe_sh 保留; MLP / MBD 压缩结果分别用于对比")
    elif use_mlp or use_mbd:
        print("\n  → 原始 probe_sh 保留; 压缩 SH 用于对比图")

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

    # ====================================================================
    # bilinear-only 极简模式: 只画 GT + 双线性(原始 SH) + 双线性(压缩 SH) + Diff
    # 跳过 SLSQP, 扩散, Φ_p per-probe MLP, fig1/fig2/fig3 等全部重计算
    # 用途: 调 probe 压缩 MLP 参数时快速看效果 (秒级跑完)
    # ====================================================================
    if bilinear_only:
        print("\n[bilinear-only] 跳过 SLSQP / 扩散 / Φ_p MLP, 只渲染 bilinear 对比")
        naive_orig = reconstruct_naive_field(
            res, probe_sh, grid_n, margin, scene.size, omega
        )
        mse_orig = float(np.mean((naive_orig - gt_field) ** 2))

        comps: list[tuple[str, np.ndarray, dict | None]] = []
        if probe_sh_comp_mlp is not None:
            comps.append(("MLP", probe_sh_comp_mlp, info_mlp))
        if probe_sh_comp_mbd is not None:
            comps.append(("MBD", probe_sh_comp_mbd, info_mbd))
        if not comps:
            comps.append(("—", probe_sh.copy(), None))

        naive_comps: dict[str, np.ndarray] = {}
        for name, sh_c, _info in comps:
            naive_comps[name] = reconstruct_naive_field(
                res, sh_c, grid_n, margin, scene.size, omega,
            )
            mse_c = float(np.mean((naive_comps[name] - gt_field) ** 2))
            rmse_d = float(np.sqrt(np.mean(
                (naive_comps[name] - naive_orig) ** 2
            )))
            print(
                f"  Bilinear·{name} vs GT MSE={mse_c:.4f}  "
                f"vs raw RMSE={rmse_d:.4f}"
            )

        n_cols = 2 + len(comps) * 2
        fig_bo, axb = plt.subplots(1, n_cols, figsize=(4.5 * n_cols, 4.5))
        if n_cols == 1:
            axb = [axb]
        vmax_show = float(max(
            gt_field.max(), naive_orig.max(),
            *(v.max() for v in naive_comps.values()), 1e-8,
        ))

        def _decorate_ax(ax_i, data, title, cmap, vmin, vmax):
            im = ax_i.imshow(
                data, origin="lower", extent=[0, 1, 0, 1],
                cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal",
            )
            ax_i.set_title(title, fontsize=9)
            for w in scene.walls or []:
                ax_i.plot([w.x0, w.x0], [w.y0, w.y1],
                          color="#00FFFF", lw=1.5, alpha=0.9)
            for pp in probe_pos:
                ax_i.plot(pp[0], pp[1], "wo", ms=2.5, mec="k", mew=0.3)
            for lt in scene.lights:
                ax_i.plot(lt.pos[0], lt.pos[1],
                          marker="x", color="lime", ms=4, mew=1.0)
            plt.colorbar(im, ax=ax_i, fraction=0.046)

        col = 0
        _decorate_ax(axb[col], gt_field, "Ground Truth", "inferno", 0, vmax_show)
        col += 1
        _decorate_ax(
            axb[col], naive_orig,
            L(f"Bilinear·原始 (MSE={mse_orig:.4f})",
              f"Bilinear·raw (MSE={mse_orig:.4f})"),
            "inferno", 0, vmax_show,
        )
        col += 1
        for name, _sh_c, info in comps:
            nc = naive_comps[name]
            mse_c = float(np.mean((nc - gt_field) ** 2))
            diff = nc - naive_orig
            rmse_d = float(np.sqrt(np.mean(diff ** 2)))
            ratio_s = f" {info['ratio']:.1f}×" if info else ""
            _decorate_ax(
                axb[col], nc,
                L(f"Bilinear·{name}{ratio_s} (MSE={mse_c:.4f})",
                  f"Bilinear·{name}{ratio_s} (MSE={mse_c:.4f})"),
                "inferno", 0, vmax_show,
            )
            col += 1
            dvm = float(np.max(np.abs(diff))) or 1e-3
            _decorate_ax(
                axb[col], diff,
                L(f"Diff·{name} RMSE={rmse_d:.4f}",
                  f"Diff·{name} RMSE={rmse_d:.4f}"),
                "bwr", -dvm, dvm,
            )
            col += 1

        parts = [f"grid={grid_n}×{grid_n} ({grid_n*grid_n} probes)"]
        if info_mlp:
            parts.append(
                f"MLP {info_mlp['params']}p/{info_mlp['ratio']:.1f}×/"
                f"RMSE={info_mlp['rmse']:.4f}"
            )
        if info_mbd:
            parts.append(
                f"MBD {info_mbd['params']}p/{info_mbd['ratio']:.1f}×/"
                f"RMSE={info_mbd['rmse']:.4f}"
            )
        fig_bo.suptitle("Bilinear-only · " + "  |  ".join(parts), fontsize=10)
        fig_bo.tight_layout(rect=[0, 0, 1, 0.94])

        out_dir = os.path.dirname(os.path.abspath(__file__))
        out_bo = os.path.join(out_dir, "result_bilinear_only.png")
        fig_bo.savefig(out_bo, dpi=150)
        print(f"已保存: {out_bo}")
        backend = matplotlib.get_backend().lower()
        if backend == "agg":
            plt.close(fig_bo)
        else:
            plt.show()  # 弹窗显示, 关窗后退出
        return

    # 训练采样点（粗网格）
    # Halton 低差异序列：方差远低于纯均匀采样，覆盖更均匀
    halton = halton_2d(num_samples, rng=rng)
    sample_xy = margin + halton * (scene.size - 2 * margin)
    gt_samples = scene.radiance_batch(sample_xy, omega)

    print(f"训练采样点: {len(sample_xy)}, probe 数: {len(probe_pos)}")
    if skip_slsqp:
        # 跳过 SLSQP 优化 (per-sample minimize 比较慢)。
        # 用 trilinear/visibility 初始化的权重 (后面 diff_weights 会再算一次)
        # 作为占位, 让下游的 reconstruct_opt_field / 可视化不至于崩。
        # MSE 指标里 SLSQP 那一项不再有意义。
        opt_weights = np.zeros(
            (len(sample_xy), probe_pos.shape[0]), dtype=np.float64
        )
        print("[skip] 跳过 SLSQP 优化, opt_weights 用零占位")
    else:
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
    print(f"  [Φ_p MLP] hidden={mlp_hidden} layers={mlp_layers} "
          f"freqs={mlp_freqs} steps={mlp_steps}")
    mlps = train_per_probe_mlps(
        probe_pos, sample_xy, mlp_target_weights,
        hidden=mlp_hidden, n_hidden=mlp_layers,
        n_freqs=mlp_freqs, fourier_sigma=3.5,
        weight_decay=1e-4,
        steps=mlp_steps, lr=0.02,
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

    # ====================================================================
    # 渲染分辨率: 把所有"依赖 res 的栅格化"集中到一个闭包里, 方便 UI 滑块
    # 实时切换分辨率而无需重新做 probe 烘焙 / SLSQP / MLP 训练。
    # ====================================================================
    n_probes = probe_pos.shape[0]

    def _render_all(r: int, sh: np.ndarray | None = None) -> dict:
        """在分辨率 r×r 下重栅格化所有可视化场。训练数据不变。

        sh: 传入的 probe SH 数组 (P, D)。None 时用闭包里 probe_sh (原始)。
            想看"用压缩后 SH 渲染长什么样"时传 probe_sh_comp。
        """
        if sh is None:
            sh = probe_sh
        xs_r = np.linspace(0, scene.size, r)
        ys_r = np.linspace(0, scene.size, r)
        gt = ground_truth_field(scene, r, omega)
        naive = reconstruct_naive_field(
            r, sh, grid_n, margin, scene.size, omega
        )
        opt = reconstruct_opt_field(
            r, sample_xy, opt_weights, sh, omega, scene.size, k=4
        )
        diff = reconstruct_opt_field(
            r, sample_xy, diff_weights, sh, omega, scene.size, k=4
        )
        mlp, w_mlp = reconstruct_mlp_field(
            r, probe_pos, sh, mlps, omega, scene.size,
            mode="absolute", normalize=True, support_half=half_box,
        )
        x_grid, y_grid = np.meshgrid(xs_r, ys_r)
        p_grid = np.stack([x_grid.ravel(), y_grid.ravel()], axis=1)
        opt_w = kidw_interpolate_weights(
            p_grid, sample_xy, mlp_target_weights, k=4
        ).reshape(r, r, n_probes)
        return dict(
            xs=xs_r, ys=ys_r,
            gt_field=gt, naive_field=naive, opt_field=opt,
            diff_field=diff, mlp_field=mlp, W_mlp=w_mlp,
            opt_W_field=opt_w,
        )

    state: dict = {
        "r": res,
        "xs": xs, "ys": ys,
        "gt_field": gt_field, "naive_field": naive_field,
        "opt_field": opt_field, "diff_field": diff_field,
        "mlp_field": mlp_field, "W_mlp": W_mlp,
        "opt_W_field": None,  # 下方计算 opt_W_field 后填入
    }

    # 用压缩 SH 跑一份并行结果, 仅用于 fig3 对比 (不影响 fig1/fig2)。
    state_comp: dict | None = None
    if probe_sh_comp is not None:
        state_comp = _render_all(res, sh=probe_sh_comp)
        state_comp["r"] = res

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
    im_diff = imshow(axes[0, 0], diff_field,
                     L("理论权重 (step 0, 无扩散)",
                       "Theoretical W (step 0, no diffusion)"),
                     0, vmax, gamma=0.5)
    im_naive = imshow(axes[0, 1], naive_field,
                      L("双线性 (易漏光)", "Bilinear (leak)"),
                      0, vmax, gamma=0.5)
    im_mlp = imshow(
        axes[0, 2], mlp_field,
        L(
            f"MLP Φ_p ({mlp_hidden}-wide, {mlp_layers} 隐层, "
            f"Fourier×{mlp_freqs})",
            f"MLP Φ_p ({mlp_hidden}-wide, {mlp_layers} hidden, "
            f"Fourier×{mlp_freqs})",
        ),
        0, vmax, gamma=0.5,
    )
    im_opt = imshow(axes[1, 0], opt_field,
                    L("优化权重 Φ_p (理论下限)",
                      "Optimized Φ_p (lower bound)"),
                    0, vmax, gamma=0.5)

    # 每 probe 的训练子集着色显示 (默认全部隐藏, 由按钮控制)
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
    im_err_naive = imshow(axes[1, 1], err_naive,
                          L("误差: 双线性", "Err: Bilinear"),
                          -err_max, err_max)
    im_err_mlp = imshow(axes[1, 2], err_mlp,
                        L("误差: MLP", "Err: MLP"),
                        -err_max, err_max)

    def _format_suptitle(r: int, mn: float, mo: float,
                         md: float, mm: float) -> str:
        tags: list[str] = []
        if probe_sh_compress_info.get("mlp"):
            m = probe_sh_compress_info["mlp"]
            tags.append(f"MLP {m['params']}p×{m['ratio']:.1f}×")
        if probe_sh_compress_info.get("mbd"):
            b = probe_sh_compress_info["mbd"]
            tags.append(f"MBD {b['params']}p×{b['ratio']:.1f}×")
        tag_cn = tag_en = ("  | SH: " + " ".join(tags)) if tags else ""
        return L(
            f"NLG 2D demo  |  render res {r}×{r}  |  probe {n_probes} 个  |  "
            f"MLP {arch_str}  |  "
            f"MSE: 双线性={mn:.4f}  SLSQP={mo:.4f}  "
            f"无扩散(step0)={md:.4f}  MLP={mm:.4f}" + tag_cn,
            f"NLG 2D demo  |  render res {r}×{r}  |  {n_probes} probes  |  "
            f"MLP {arch_str}  |  "
            f"MSE: bilinear={mn:.4f}  SLSQP={mo:.4f}  "
            f"no-diffusion(step0)={md:.4f}  MLP={mm:.4f}" + tag_en,
        )

    suptitle_artist = fig.suptitle(
        _format_suptitle(res, mse_naive, mse_opt, mse_diff, mse_mlp),
        fontsize=12, y=0.995,
    )
    # 底部预留区域给 profile + 滑块
    fig.subplots_adjust(
        left=0.04, right=0.98, top=0.93, bottom=0.22,
        wspace=0.20, hspace=0.30,
    )

    y_cut = 0.5
    j_cut = int(np.argmin(np.abs(ys - y_cut)))
    axes_profile = fig.add_axes([0.08, 0.10, 0.84, 0.10])
    (line_gt,) = axes_profile.plot(xs, gt_field[j_cut], "k-",
                                   label="GT", lw=2)
    (line_naive,) = axes_profile.plot(xs, naive_field[j_cut], "r--",
                                      label=L("双线性", "Bilinear"))
    (line_opt,) = axes_profile.plot(xs, opt_field[j_cut], "g-",
                                    label=L("优化权重", "Optimized"))
    (line_mlp,) = axes_profile.plot(xs, mlp_field[j_cut], "b-",
                                    label=L("MLP", "MLP"))
    for w in scene.walls or []:
        axes_profile.axvline(w.x0, color="cyan", alpha=0.5)
    axes_profile.set_xlabel("x @ y=0.5")
    axes_profile.legend(loc="upper right", ncol=4, fontsize=8)
    axes_profile.grid(True, alpha=0.3)
    axes_profile.set_xlim(0, scene.size)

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
    state["opt_W_field"] = opt_W_field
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
        # 永远从 state 读, 这样滑块改 render res 后 fig2 也同步刷新
        opt_W_cur = state["opt_W_field"]
        W_mlp_cur = state["W_mlp"]
        for a in ax_dbg:
            a.clear()
        ax_dbg[0].imshow(
            opt_W_cur[..., p], origin="lower", extent=[0, 1, 0, 1],
            cmap="viridis", vmin=0.0, vmax=1.0, aspect="equal",
        )
        ax_dbg[0].set_title(
            L(f"GT 权重 W_{p}(x) (IDW)", f"GT W_{p}(x) (IDW)")
        )
        ax_dbg[1].imshow(
            W_mlp_cur[..., p], origin="lower", extent=[0, 1, 0, 1],
            cmap="viridis", vmin=0.0, vmax=1.0, aspect="equal",
        )
        ax_dbg[1].set_title(
            L(f"MLP 权重 W_{p}(x)", f"MLP W_{p}(x)")
        )
        diff = W_mlp_cur[..., p] - opt_W_cur[..., p]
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

    # ====================================================================
    # fig3: probe SH 压缩对比 (仅当 --probe-compress mlp 开启)
    # 2 行 × 3 列:
    #   行 0: Bilinear (原始 SH) | Bilinear (压缩 SH) | Diff
    #   行 1: MLP Φ_p (原始 SH)   | MLP Φ_p (压缩 SH)  | Diff
    # 主图 (fig1) 一直用原始 SH; fig3 专门看压缩造成的误差。
    # ====================================================================
    fig3 = None
    im_cmp = {}  # 保存 imshow 句柄, 用于 slider 重渲

    def _build_compress_fig() -> None:
        """构造 fig3 (压缩对比). 假设 state_comp 已经计算好。"""
        nonlocal fig3
        assert state_comp is not None
        fig3 = plt.figure(figsize=(15, 9))
        mlp_info = probe_sh_compress_info.get("mlp", {})
        fig3.suptitle(
            L(
                f"Probe SH 压缩对比 (MLP)  |  原始 SH = {probe_sh.shape[0]}×"
                f"{probe_sh.shape[1]} floats ({mlp_info.get('orig_bytes', 0)} B)"
                f"  |  MLP = {mlp_info.get('params', 0)} params "
                f"({mlp_info.get('stored_bytes', 0)} B)"
                f"  |  压缩比 {mlp_info.get('ratio', 0):.2f}×",
                f"Probe SH compression (MLP)  |  raw = {probe_sh.shape[0]}×"
                f"{probe_sh.shape[1]} floats ({mlp_info.get('orig_bytes', 0)} B)"
                f"  |  MLP = {mlp_info.get('params', 0)} params "
                f"({mlp_info.get('stored_bytes', 0)} B)"
                f"  |  ratio {mlp_info.get('ratio', 0):.2f}x",
            ),
            fontsize=11,
        )
        ax_cmp = fig3.subplots(2, 3)

        v_vmax = float(max(state["gt_field"].max(), 1e-8))

        # 行 0: bilinear
        im_cmp["naive_orig"] = ax_cmp[0, 0].imshow(
            state["naive_field"], origin="lower", extent=[0, 1, 0, 1],
            cmap="inferno", vmin=0, vmax=v_vmax, aspect="equal",
        )
        ax_cmp[0, 0].set_title(L("双线性 (原始 SH)", "Bilinear (raw SH)"))
        im_cmp["naive_comp"] = ax_cmp[0, 1].imshow(
            state_comp["naive_field"], origin="lower", extent=[0, 1, 0, 1],
            cmap="inferno", vmin=0, vmax=v_vmax, aspect="equal",
        )
        ax_cmp[0, 1].set_title(L("双线性 (压缩 SH)", "Bilinear (compressed SH)"))
        diff_naive = state_comp["naive_field"] - state["naive_field"]
        nvm = float(np.max(np.abs(diff_naive))) or 1e-3
        im_cmp["naive_diff"] = ax_cmp[0, 2].imshow(
            diff_naive, origin="lower", extent=[0, 1, 0, 1],
            cmap="bwr", vmin=-nvm, vmax=nvm, aspect="equal",
        )
        ax_cmp[0, 2].set_title(
            L(f"差 (压缩 − 原始)  RMSE={np.sqrt(np.mean(diff_naive**2)):.4f}",
              f"diff (comp − raw)  RMSE={np.sqrt(np.mean(diff_naive**2)):.4f}")
        )

        # 行 1: MLP Φ_p
        im_cmp["mlp_orig"] = ax_cmp[1, 0].imshow(
            state["mlp_field"], origin="lower", extent=[0, 1, 0, 1],
            cmap="inferno", vmin=0, vmax=v_vmax, aspect="equal",
        )
        ax_cmp[1, 0].set_title(L("MLP Φ_p (原始 SH)", "MLP Φ_p (raw SH)"))
        im_cmp["mlp_comp"] = ax_cmp[1, 1].imshow(
            state_comp["mlp_field"], origin="lower", extent=[0, 1, 0, 1],
            cmap="inferno", vmin=0, vmax=v_vmax, aspect="equal",
        )
        ax_cmp[1, 1].set_title(
            L("MLP Φ_p (压缩 SH)", "MLP Φ_p (compressed SH)")
        )
        diff_mlp = state_comp["mlp_field"] - state["mlp_field"]
        mvm = float(np.max(np.abs(diff_mlp))) or 1e-3
        im_cmp["mlp_diff"] = ax_cmp[1, 2].imshow(
            diff_mlp, origin="lower", extent=[0, 1, 0, 1],
            cmap="bwr", vmin=-mvm, vmax=mvm, aspect="equal",
        )
        im_cmp["mlp_diff_ax"] = ax_cmp[1, 2]
        im_cmp["naive_diff_ax"] = ax_cmp[0, 2]
        ax_cmp[1, 2].set_title(
            L(f"差 (压缩 − 原始)  RMSE={np.sqrt(np.mean(diff_mlp**2)):.4f}",
              f"diff (comp − raw)  RMSE={np.sqrt(np.mean(diff_mlp**2)):.4f}")
        )

        # 标注墙 + probe + 光源 (跟 fig1 风格一致, 但简化版)
        for ax_row in ax_cmp:
            for a in ax_row:
                for w in scene.walls or []:
                    a.plot([w.x0, w.x0], [w.y0, w.y1],
                           color="#00FFFF", lw=2.0, alpha=0.9)
                for pp in probe_pos:
                    a.plot(pp[0], pp[1], "wo", ms=2.5, mec="k", mew=0.3)
                for lt in scene.lights:
                    a.plot(lt.pos[0], lt.pos[1],
                           marker="x", color="lime", ms=4, mew=1.0)
                a.set_xlim(0, scene.size)
                a.set_ylim(0, scene.size)

        for ax_row in ax_cmp:
            for a in ax_row[:2]:
                plt.colorbar(a.images[0], ax=a, fraction=0.046)
            plt.colorbar(ax_row[2].images[0], ax=ax_row[2], fraction=0.046)

        fig3.tight_layout(rect=[0, 0, 1, 0.95])

    if state_comp is not None:
        _build_compress_fig()

    # ====================================================================
    # 渲染分辨率滑块 (主窗口底部): 拖动改变 res, 鼠标松开时触发重栅格化。
    # 训练数据/权重不变, 只重算 5 个可视化场 + opt_W_field + 1D profile +
    # 误差图 + suptitle MSE, 并同步刷新 fig2 (逐 probe W 对比)。
    # ====================================================================
    from matplotlib.widgets import Slider as _Slider

    slider_ax = fig.add_axes([0.20, 0.025, 0.50, 0.025])
    slider_res = _Slider(
        ax=slider_ax,
        label=L("渲染分辨率", "Render res"),
        valmin=RENDER_RES_MIN, valmax=RENDER_RES_MAX,
        valinit=res, valstep=RENDER_RES_STEP,
        valfmt="%d",
    )
    status_ax = fig.add_axes([0.72, 0.025, 0.22, 0.025])
    status_ax.axis("off")
    status_text = status_ax.text(
        0.0, 0.5,
        L(f"当前 {res}×{res} (松开鼠标重渲染)",
          f"current {res}×{res} (release mouse to re-render)"),
        va="center", ha="left", fontsize=9,
    )

    def _apply_res(new_r: int) -> None:
        new_r = int(round(new_r / RENDER_RES_STEP) * RENDER_RES_STEP)
        new_r = max(RENDER_RES_MIN, min(RENDER_RES_MAX, new_r))
        if new_r == state["r"]:
            return
        print(f"  [render] 重栅格化 res={new_r} ...", flush=True)
        status_text.set_text(
            L(f"渲染中 {new_r}×{new_r} ...", f"rendering {new_r}×{new_r} ...")
        )
        fig.canvas.draw_idle()
        fields = _render_all(new_r)
        state.update(fields)
        state["r"] = new_r

        im_diff.set_data(fields["diff_field"])
        im_naive.set_data(fields["naive_field"])
        im_mlp.set_data(fields["mlp_field"])
        im_opt.set_data(fields["opt_field"])
        gt_new = fields["gt_field"]
        im_err_naive.set_data(fields["naive_field"] - gt_new)
        im_err_mlp.set_data(fields["mlp_field"] - gt_new)

        j_cut_new = int(np.argmin(np.abs(fields["ys"] - y_cut)))
        line_gt.set_data(fields["xs"], gt_new[j_cut_new])
        line_naive.set_data(fields["xs"], fields["naive_field"][j_cut_new])
        line_opt.set_data(fields["xs"], fields["opt_field"][j_cut_new])
        line_mlp.set_data(fields["xs"], fields["mlp_field"][j_cut_new])
        axes_profile.relim()
        axes_profile.autoscale_view(scalex=False, scaley=True)

        mn = float(np.mean((fields["naive_field"] - gt_new) ** 2))
        mo = float(np.mean((fields["opt_field"] - gt_new) ** 2))
        md = float(np.mean((fields["diff_field"] - gt_new) ** 2))
        mm = float(np.mean((fields["mlp_field"] - gt_new) ** 2))
        suptitle_artist.set_text(_format_suptitle(new_r, mn, mo, md, mm))

        _draw_probe(probe_idx[0])

        # 同步 fig3 (probe SH 压缩对比), 如果开启了压缩
        if state_comp is not None and fig3 is not None:
            fields_c = _render_all(new_r, sh=probe_sh_comp)
            state_comp.update(fields_c)
            state_comp["r"] = new_r
            im_cmp["naive_orig"].set_data(fields["naive_field"])
            im_cmp["naive_comp"].set_data(fields_c["naive_field"])
            diff_naive_new = fields_c["naive_field"] - fields["naive_field"]
            nvm = float(np.max(np.abs(diff_naive_new))) or 1e-3
            im_cmp["naive_diff"].set_data(diff_naive_new)
            im_cmp["naive_diff"].set_clim(-nvm, nvm)
            im_cmp["naive_diff_ax"].set_title(
                L(
                    f"差 (压缩 − 原始)  "
                    f"RMSE={np.sqrt(np.mean(diff_naive_new**2)):.4f}",
                    f"diff (comp − raw)  "
                    f"RMSE={np.sqrt(np.mean(diff_naive_new**2)):.4f}",
                )
            )
            im_cmp["mlp_orig"].set_data(fields["mlp_field"])
            im_cmp["mlp_comp"].set_data(fields_c["mlp_field"])
            diff_mlp_new = fields_c["mlp_field"] - fields["mlp_field"]
            mvm = float(np.max(np.abs(diff_mlp_new))) or 1e-3
            im_cmp["mlp_diff"].set_data(diff_mlp_new)
            im_cmp["mlp_diff"].set_clim(-mvm, mvm)
            im_cmp["mlp_diff_ax"].set_title(
                L(
                    f"差 (压缩 − 原始)  "
                    f"RMSE={np.sqrt(np.mean(diff_mlp_new**2)):.4f}",
                    f"diff (comp − raw)  "
                    f"RMSE={np.sqrt(np.mean(diff_mlp_new**2)):.4f}",
                )
            )
            fig3.canvas.draw_idle()

        status_text.set_text(
            L(f"当前 {new_r}×{new_r} (松开鼠标重渲染)",
              f"current {new_r}×{new_r} (release mouse to re-render)")
        )
        fig.canvas.draw_idle()
        print(
            f"  [render] 完成 res={new_r}  "
            f"MSE: bilinear={mn:.4f} SLSQP={mo:.4f} "
            f"step0={md:.4f} MLP={mm:.4f}",
            flush=True,
        )

    def _on_slider_release(event):
        # 仅在滑块轴上松开鼠标时触发重渲, 避免拖动过程中频繁卡顿
        if event.inaxes is not slider_ax:
            return
        _apply_res(int(slider_res.val))

    fig.canvas.mpl_connect("button_release_event", _on_slider_release)

    out_dir = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(out_dir, "result.png")
    out_dbg = os.path.join(out_dir, "result_probe.png")
    out_cmp = os.path.join(out_dir, "result_compress.png")
    backend = matplotlib.get_backend().lower()
    saved_files = [out, out_dbg]
    if fig3 is not None:
        saved_files.append(out_cmp)
    if backend == "agg":
        fig.savefig(out, dpi=150)
        fig2.savefig(out_dbg, dpi=150)
        if fig3 is not None:
            fig3.savefig(out_cmp, dpi=150)
        print(
            "无可用窗口 backend，已保存图片: " + ", ".join(saved_files)
        )
    else:
        fig.savefig(out, dpi=150)
        fig2.savefig(out_dbg, dpi=150)
        if fig3 is not None:
            fig3.savefig(out_cmp, dpi=150)
        print(
            "已保存: " + " / ".join(saved_files) + "（关窗退出）"
        )
        plt.show()


RENDER_RES_MIN = 64
RENDER_RES_MAX = 512
RENDER_RES_STEP = 16


def main() -> None:
    parser = argparse.ArgumentParser(description="2D NLG 漏光对比")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--res", type=int, default=256,
        help=(
            "渲染分辨率 (栅格化 GT / Bilinear / Optimized / MLP / W_mlp "
            "等可视化场, 仅影响显示, 不影响 probe 烘焙 / SLSQP / MLP 训练; "
            f"可在主窗口底部滑块实时调整, 范围 [{RENDER_RES_MIN}, "
            f"{RENDER_RES_MAX}], 步长 {RENDER_RES_STEP})"
        ),
    )
    parser.add_argument(
        "--num-samples", type=int, default=8000,
        help="随机训练采样点数量",
    )
    parser.add_argument(
        "--grid-n", type=int, default=8,
        help="probe 网格边数 (probe 总数 = grid_n²)",
    )
    parser.add_argument(
        "--probe-compress", choices=["none", "mlp", "mbd", "both"], default="none",
        help=(
            "probe SH 压缩方案: 'none' 原始 SH; 'mlp' 神经网络; "
            "'mbd' Moving Basis Decomposition (brick 内 SVD 局部基); "
            "'both' 同时跑 MLP 和 MBD 做对比"
        ),
    )
    parser.add_argument(
        "--probe-mlp-hidden", type=int, default=16,
        help="probe SH 压缩 MLP 的隐藏层宽度",
    )
    parser.add_argument(
        "--probe-mlp-layers", type=int, default=2,
        help="probe SH 压缩 MLP 的隐藏层数",
    )
    parser.add_argument(
        "--probe-mlp-freqs", type=int, default=4,
        help="probe SH 压缩 MLP 的 Fourier 编码频段数 (0 = 直接喂坐标)",
    )
    parser.add_argument(
        "--probe-mlp-steps", type=int, default=4000,
        help="probe SH 压缩 MLP 的训练步数",
    )
    parser.add_argument(
        "--probe-mlp-optimizer", choices=["adam", "sgd"], default="adam",
        help=(
            "probe SH 压缩 MLP 的优化器: 'adam' (默认, 自适应 lr+动量, "
            "约 5-10× SGD 速度); 'sgd' 用于对比 baseline"
        ),
    )
    parser.add_argument(
        "--no-probe-mlp-normalize", action="store_true",
        help=(
            "关闭 probe SH 压缩 MLP 的 per-channel 归一化 "
            "(默认开启, 让各 SH 系数方差均衡)"
        ),
    )
    parser.add_argument(
        "--probe-mbd-rank", type=int, default=0,
        help=(
            "MBD 每个 brick 内保留的 SVD 基数量 K (0=自动, 按 99.9% 方差); "
            "越小压缩比越高但误差越大"
        ),
    )
    parser.add_argument(
        "--probe-mbd-brick-n", type=int, default=4,
        help="MBD brick 边长 (每 brick 含 brick_n² 个 probe, 在 brick 内 SVD 找基)",
    )
    parser.add_argument(
        "--mlp-steps", type=int, default=4000,
        help=(
            "Φ_p 权重函数 per-probe MLP 训练步数 (主要耗时项, "
            "测试时可调小如 500 / 1000 加速)"
        ),
    )
    parser.add_argument(
        "--skip-slsqp", action="store_true",
        help=(
            "跳过 SLSQP 逐点优化 (per-sample minimize 很慢); "
            "开启时 SLSQP 面板为 0, 其它面板不受影响"
        ),
    )
    parser.add_argument(
        "--bilinear-only", action="store_true",
        help=(
            "极简模式: GT + 双线性(原始/MLP/MBD) + Diff 对比; "
            "跳过 SLSQP/扩散/Φ_p MLP; 自动 --probe-compress both"
        ),
    )
    args = parser.parse_args()
    r = max(RENDER_RES_MIN, min(RENDER_RES_MAX, int(args.res)))
    r = int(round(r / RENDER_RES_STEP) * RENDER_RES_STEP)
    if r != args.res:
        print(
            f"  [info] --res {args.res} 已对齐到滑块网格: {r} "
            f"(范围 {RENDER_RES_MIN}-{RENDER_RES_MAX}, 步长 {RENDER_RES_STEP})"
        )
    run_demo(
        seed=args.seed,
        res=r,
        num_samples=args.num_samples,
        grid_n=args.grid_n,
        probe_compress=args.probe_compress,
        probe_mlp_hidden=args.probe_mlp_hidden,
        probe_mlp_layers=args.probe_mlp_layers,
        probe_mlp_freqs=args.probe_mlp_freqs,
        probe_mlp_steps=args.probe_mlp_steps,
        probe_mlp_optimizer=args.probe_mlp_optimizer,
        probe_mlp_normalize=not args.no_probe_mlp_normalize,
        probe_mbd_rank=args.probe_mbd_rank,
        probe_mbd_brick_n=args.probe_mbd_brick_n,
        mlp_steps=args.mlp_steps,
        skip_slsqp=args.skip_slsqp,
        bilinear_only=args.bilinear_only,
    )


if __name__ == "__main__":
    main()
