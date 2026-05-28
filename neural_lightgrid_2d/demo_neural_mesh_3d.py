"""
demo_neural_mesh_3d.py
3D 真实 mesh 上验证 per-mesh MLP encoding pipeline:

    mesh  ──voxelize──>  GT voxel grid (occ, albedo)            (基线)
    mesh  ──sample──>    训练 MLP (x,y,z) → (occ, r, g, b)
                            │
                            └──bake──>  MLP voxel grid           (你的方案)

对比:
    - L1 / 二值化错分率 / 存储压缩比
    - 三个正交切片可视化 (occ + albedo, GT 与 MLP 并排)

依赖: trimesh (pip install trimesh)
默认 mesh: Stanford Bunny (放在 ./assets/)

用法:
    python demo_neural_mesh_3d.py
    python demo_neural_mesh_3d.py --voxel-res 64 --hidden 64 --layers 3 --freqs 6
"""

from __future__ import annotations

import argparse
import os
import time
import numpy as np
import trimesh

import demo                                   # noqa: F401 (backend + CJK)
import matplotlib                             # noqa: E402
import matplotlib.pyplot as plt               # noqa: E402
from scipy.ndimage import (                   # noqa: E402
    binary_fill_holes, binary_closing, gaussian_filter,
)
from scipy.spatial import ConvexHull          # noqa: E402
from matplotlib.path import Path as MplPath   # noqa: E402

L = demo.L

ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


# =====================================================================
# Mesh 加载 + 归一化到 [-1, 1]^3 (保持比例, 最长边贴到 ±0.9)
# =====================================================================

def load_mesh_normalized(path: str) -> trimesh.Trimesh:
    m = trimesh.load(path, force="mesh")
    if not isinstance(m, trimesh.Trimesh):
        raise RuntimeError(f"加载的不是单个 mesh: {type(m)}")

    # 中心化 + 缩放
    center = (m.bounds[0] + m.bounds[1]) * 0.5
    m.vertices = m.vertices - center
    extent = float(m.extents.max())
    m.vertices = m.vertices * (1.8 / extent)

    # Bunny 等模型底部有洞, 尝试补一下 (对 contains() 友好)
    try:
        trimesh.repair.fill_holes(m)
    except Exception:
        pass

    return m


# =====================================================================
# Procedural albedo: 让 MLP 真要学一点纹理 (而不是只学占据)
#   - 基础颜色随高度 y 渐变
#   - 表面 cos-cos 高频调制 (模拟纹理细节)
# =====================================================================

def procedural_albedo(pos: np.ndarray) -> np.ndarray:
    h = (pos[:, 1] + 1.0) * 0.5
    base = np.stack([
        0.85 + 0.10 * (1.0 - h),
        0.35 + 0.55 * h,
        0.30 + 0.55 * h,
    ], axis=1)
    tex = 1.0 + 0.20 * np.cos(8.0 * np.pi * pos[:, 0]) * \
                       np.cos(8.0 * np.pi * pos[:, 2])
    return np.clip(base * tex[:, None], 0.0, 1.0)


# =====================================================================
# 快速 inside lookup: 一次性把 mesh 栅格化成 bool grid, 后续查询全 O(1)
# 比 mesh.contains() (纯 python ray-cast) 快 100× 以上
# =====================================================================

def _close_bottom_axis(matrix: np.ndarray, axis: int) -> np.ndarray:
    """对底部开洞的 mesh (如 bunny): 找到 axis 方向上第一个非空层,
    用该层 surface voxels 的 2D 凸包填满, 让 binary_fill_holes 能闭合内部.
    """
    mat = matrix.copy()
    other = [i for i in range(3) if i != axis]
    nz = np.where(mat.any(axis=tuple(other)))[0]
    if len(nz) == 0:
        return mat
    bottom_idx = nz[0]
    # 取该层 2D 切片
    slc = [slice(None), slice(None), slice(None)]
    slc[axis] = bottom_idx
    bot = mat[tuple(slc)]
    pts = np.argwhere(bot)
    if len(pts) < 3:
        return mat
    try:
        hull = ConvexHull(pts)
        path = MplPath(pts[hull.vertices])
        s0, s1 = bot.shape
        ii, jj = np.meshgrid(np.arange(s0), np.arange(s1), indexing="ij")
        coords = np.stack([ii.ravel(), jj.ravel()], axis=1)
        inside = path.contains_points(coords).reshape(bot.shape)
        bot_capped = bot | inside
        mat[tuple(slc)] = bot_capped
    except Exception as e:
        print(f"  [warn] _close_bottom_axis(axis={axis}): {e}")
    return mat


class FastInsideLookup:
    """把 mesh 在 lookup_res 下栅格化, 之后 inside 查询走 numpy 索引.
    依赖 trimesh.voxelized() + scipy.binary_fill_holes (+ 可选封底),
    比 mesh.contains() (ray-cast) 快几个数量级.
    """

    def __init__(
        self, mesh: trimesh.Trimesh, lookup_res: int,
        cap_axis: int = 1,
    ):
        self.lookup_res = lookup_res
        self.pitch = 2.0 / lookup_res

        t0 = time.time()
        vg = mesh.voxelized(pitch=self.pitch)
        print(f"  surface voxelize 用时 {time.time()-t0:.1f}s, "
              f"surface voxels = {int(vg.matrix.sum())}")

        matrix = np.ascontiguousarray(vg.matrix)
        surface_count = int(matrix.sum())

        # 1) 直接 fill (闭合 mesh 没问题)
        t0 = time.time()
        filled = binary_fill_holes(matrix)
        c1 = int(filled.sum())
        print(f"  scipy.binary_fill_holes 用时 {time.time()-t0:.2f}s, "
              f"filled voxels = {c1}")

        # 2) 不够 → binary_closing 闭合表面小缝 + 再 fill
        if c1 < surface_count * 1.5:
            t0 = time.time()
            closed = binary_closing(matrix, iterations=2)
            filled_c = binary_fill_holes(closed)
            c_c = int(filled_c.sum())
            print(f"  binary_closing+fill 用时 {time.time()-t0:.2f}s, "
                  f"filled voxels = {c_c}")
            if c_c > c1:
                filled = filled_c
                c1 = c_c

        # 3) 仍不够 → 沿指定轴封底
        if cap_axis >= 0 and c1 < surface_count * 1.5:
            print(f"  [hole detected] 尝试沿 axis={cap_axis} 封底")
            t0 = time.time()
            capped = _close_bottom_axis(matrix, cap_axis)
            capped = binary_closing(capped, iterations=2)
            filled_cap = binary_fill_holes(capped)
            c_cap = int(filled_cap.sum())
            print(f"  cap+close+fill 用时 {time.time()-t0:.2f}s, "
                  f"filled voxels = {c_cap}")
            if c_cap > c1:
                filled = filled_cap
                c1 = c_cap

        # 4) 兜底: 多轴方向都封一遍
        if c1 < surface_count * 1.5:
            print(f"  [still leaking] 尝试六个面都封")
            t0 = time.time()
            tmp = matrix.copy()
            for ax in range(3):
                tmp = _close_bottom_axis(tmp, ax)
                tmp = _close_bottom_axis(tmp[::-1, ::-1, ::-1], ax)[::-1, ::-1, ::-1]
            tmp = binary_closing(tmp, iterations=2)
            filled_all = binary_fill_holes(tmp)
            c_all = int(filled_all.sum())
            print(f"  all-side cap 用时 {time.time()-t0:.2f}s, "
                  f"filled voxels = {c_all}")
            if c_all > c1:
                filled = filled_all

        self.matrix = filled
        self.corner = np.array(vg.bounds[0])
        self.shape = np.array(self.matrix.shape)
        print(f"  matrix shape: {tuple(self.shape)}  "
              f"final inside voxels: {int(self.matrix.sum())}  "
              f"bounds_corner: {self.corner.round(3).tolist()}")

    def inside(self, P: np.ndarray) -> np.ndarray:
        """P (N, 3) world coords → (N,) bool"""
        idx = np.floor((P - self.corner) / self.pitch).astype(np.int64)
        ok = np.all((idx >= 0) & (idx < self.shape), axis=1)
        out = np.zeros(len(P), dtype=bool)
        if ok.any():
            v = idx[ok]
            out[ok] = self.matrix[v[:, 0], v[:, 1], v[:, 2]]
        return out

    def random_inside_points(self, n: int, rng) -> np.ndarray:
        """从已 fill 的 voxel grid 中随机抽 inside voxel, 各加 ±0.5 pitch 扰动"""
        sp = np.argwhere(self.matrix)
        if len(sp) == 0:
            return np.zeros((0, 3))
        sel = rng.integers(0, len(sp), size=n)
        centers = (sp[sel] + 0.5) * self.pitch + self.corner
        jitter = rng.uniform(-self.pitch, self.pitch, size=centers.shape) * 1.2
        return centers + jitter


def voxelize_gt(
    inside_lookup: FastInsideLookup, res: int,
) -> tuple[np.ndarray, np.ndarray]:
    """在 [-1, 1]^3 上规则采样 res^3, 用快速 lookup 判内"""
    xs = np.linspace(-1.0 + 1.0 / res, 1.0 - 1.0 / res, res)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    t0 = time.time()
    inside = inside_lookup.inside(P)
    print(f"  inside lookup 用时 {time.time()-t0:.2f}s, "
          f"内点 {inside.sum()}/{len(P)} ({100*inside.mean():.1f}%)")
    occ = inside.astype(np.float64).reshape(res, res, res)
    albedo = np.zeros((res, res, res, 3), dtype=np.float64)
    if inside.any():
        alb = procedural_albedo(P[inside])
        albedo.reshape(-1, 3)[inside] = alb
    return occ, albedo


# =====================================================================
# 自动 MLP sizing
# 基本观察:
#   - mesh 是 2D 流形, 表面 voxel 数 ~ O(voxel_res^2)
#   - MLP 拟合的本质就是把表面分布编码进权重,
#     所以参数量也应该按 res^2 阶梯增长.
#   - 太小: 欠拟合, 表面糊掉 / albedo 抖动
#   - 太大: 过拟合, 训练时间长, runtime 也慢
# 经验阶梯 (实测在 armadillo 上效果可接受):
#   res ≤ 16 :  hidden 8  layers 2  freqs 2   ~ 0.8 KB
#   res ≤ 24 :  hidden 12 layers 2  freqs 2   ~ 1.5 KB
#   res ≤ 32 :  hidden 16 layers 2  freqs 3   ~ 2.5 KB
#   res ≤ 48 :  hidden 20 layers 3  freqs 3   ~ 5  KB
#   res ≤ 64 :  hidden 24 layers 3  freqs 4   ~ 7.5 KB
#   res ≤ 96 :  hidden 32 layers 3  freqs 4   ~ 12 KB
#   res >  96 :  hidden 48 layers 4  freqs 5   ~ 35 KB
# =====================================================================

_MLP_TIERS = [
    # (res_max, hidden, layers, freqs)
    (16,  8,  2, 2),
    (24,  12, 2, 2),
    (32,  16, 2, 3),
    (48,  20, 3, 3),
    (64,  24, 3, 4),
    (96,  32, 3, 4),
    (10**9, 48, 4, 5),
]


def estimate_mlp_params(hidden: int, layers: int, freqs: int,
                        out_dim: int = 4) -> int:
    """估算 MLP 参数量 (与 demo._init_mlp 保持一致)."""
    in_dim = max(3, 6 * freqs)
    n = (in_dim + 1) * hidden
    for _ in range(layers - 1):
        n += (hidden + 1) * hidden
    n += (hidden + 1) * out_dim
    return n


def auto_size_mlp(voxel_res: int, scale: float = 1.0
                  ) -> tuple[int, int, int]:
    """根据 voxel_res 自动选 (hidden, layers, freqs).

    scale > 1: 放大 hidden, 容量增加;  scale < 1: 缩小, 容量减少.
    """
    for res_max, h, l, f in _MLP_TIERS:
        if voxel_res <= res_max:
            base = (h, l, f)
            break
    h, l, f = base
    if abs(scale - 1.0) > 1e-6:
        h = max(4, int(round(h * scale)))
    return h, l, f


# =====================================================================
# Per-mesh MLP 训练
# 输入: (x, y, z) Fourier-encoded
# 输出: (occ, r, g, b)
# =====================================================================

def train_mesh_mlp_3d(
    inside_lookup: FastInsideLookup,
    hidden: int, layers: int, freqs: int,
    fourier_sigma: float,
    steps: int, n_samples: int, batch: int,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    freqs_arr = demo._make_fourier_freqs(freqs, sigma=fourier_sigma)

    # 采样: 一半均匀分布 + 一半在 inside voxel 附近, 缓解严重的类不平衡
    P_uniform = rng.uniform(-1.0, 1.0, size=(n_samples // 2, 3))
    P_near = inside_lookup.random_inside_points(
        n_samples - n_samples // 2, rng,
    )
    P = np.concatenate([P_uniform, P_near], axis=0) if len(P_near) > 0 \
        else P_uniform

    t0 = time.time()
    inside = inside_lookup.inside(P)
    print(f"  训练数据 inside 用时 {time.time() - t0:.2f}s "
          f"({inside.sum()}/{len(P)} 内点)")

    occ = inside.astype(np.float64)
    albedo = np.zeros((n_samples, 3))
    if inside.any():
        albedo[inside] = procedural_albedo(P[inside])
    y_all = np.concatenate([occ[:, None], albedo], axis=1)

    if freqs > 0:
        X_all = demo._fourier_encode(P, freqs_arr)
        in_dim = 6 * freqs                      # 3 dim × 2 (sin,cos) × freqs
    else:
        X_all = P
        in_dim = 3
    out_dim = 4

    net = demo._init_mlp(in_dim, hidden, out_dim, layers, rng)
    state = demo._init_adam_state(net)
    n_params = demo.count_mlp_params(net)
    print(f"  MLP: in={in_dim} hidden={hidden} layers={layers} out={out_dim} "
          f"params={n_params}")

    lr = 0.005
    N = len(y_all)
    loss = float("inf")
    t0 = time.time()
    for step in range(steps):
        # mini-batch
        idx = rng.integers(0, N, size=min(batch, N))
        X = X_all[idx]; y = y_all[idx]

        progress = step / max(1, steps - 1)
        cur_lr = lr * (0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * progress)))

        out, zs, acts = demo._mlp_forward(net, X)
        err = out - y
        loss = float(np.mean(err * err))
        if loss < 1e-9:
            break
        grads = demo._mlp_backward(net, zs, acts, 2 * err / len(y))
        demo._mlp_apply_grads_adam(net, grads, state, cur_lr, t=step + 1)

        if step % max(1, steps // 10) == 0 or step == steps - 1:
            print(f"    step {step:5d}/{steps}  loss={loss:.4e}  "
                  f"lr={cur_lr:.4e}")
    print(f"  训练用时 {time.time() - t0:.1f}s, final loss={loss:.4e}")

    return {
        "layers": net,
        "fourier_freqs": freqs_arr,
        "loss": loss,
        "n_params": n_params,
    }


# =====================================================================
# 用训练好的 MLP 烘焙 voxel grid
# =====================================================================

def bake_voxel_from_mlp(
    mlp: dict, res: int, batch: int = 200_000,
) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-1.0 + 1.0 / res, 1.0 - 1.0 / res, res)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)

    out_all = np.zeros((len(P), 4), dtype=np.float64)
    t0 = time.time()
    for s in range(0, len(P), batch):
        e = min(s + batch, len(P))
        Xe = demo._maybe_encode(mlp, P[s:e])
        out_all[s:e], _, _ = demo._mlp_forward(mlp["layers"], Xe)
    print(f"  bake 用时 {time.time() - t0:.1f}s")

    occ = np.clip(out_all[:, 0], 0.0, 1.0).reshape(res, res, res)
    albedo = np.clip(out_all[:, 1:4], 0.0, 1.0).reshape(res, res, res, 3)
    return occ, albedo


# =====================================================================
# 可视化: 三个正交中切片
# =====================================================================

def _imshow_xy(ax, arr_xy, **kw):
    """arr_xy[i, j] 中 i=x, j=y → 转成 (y, x) 再 origin='lower'"""
    if arr_xy.ndim == 2:
        ax.imshow(arr_xy.T, origin="lower", **kw)
    else:                                       # (X, Y, 3)
        ax.imshow(arr_xy.transpose(1, 0, 2), origin="lower", **kw)
    ax.set_xticks([]); ax.set_yticks([])


def plot_slices(
    occ_gt, alb_gt, occ_mlp, alb_mlp, suptitle: str, out_path: str,
):
    res = occ_gt.shape[0]
    mid = res // 2

    fig, axes = plt.subplots(3, 5, figsize=(18, 10))
    fig.suptitle(suptitle, fontsize=10)

    planes = [
        ("XY (z=mid)", lambda v: v[:, :, mid]),
        ("XZ (y=mid)", lambda v: v[:, mid, :]),
        ("YZ (x=mid)", lambda v: v[mid, :, :]),
    ]

    for r, (name, slc) in enumerate(planes):
        og = slc(occ_gt)
        om = slc(occ_mlp)
        ag = slc(alb_gt)
        am = slc(alb_mlp)
        diff = np.abs(om - og)

        _imshow_xy(axes[r, 0], og, cmap="gray", vmin=0, vmax=1)
        axes[r, 0].set_title(L(f"occ GT — {name}", f"occ GT — {name}"),
                             fontsize=9)
        _imshow_xy(axes[r, 1], om, cmap="gray", vmin=0, vmax=1)
        axes[r, 1].set_title(L(f"occ MLP — {name}", f"occ MLP — {name}"),
                             fontsize=9)
        _imshow_xy(axes[r, 2], diff, cmap="hot", vmin=0, vmax=1)
        axes[r, 2].set_title(L(f"|occ MLP-GT|  mean={diff.mean():.3f}",
                               f"|occ MLP-GT|  mean={diff.mean():.3f}"),
                             fontsize=9)
        _imshow_xy(axes[r, 3], ag, vmin=0, vmax=1)
        axes[r, 3].set_title(L(f"albedo GT — {name}",
                               f"albedo GT — {name}"), fontsize=9)
        _imshow_xy(axes[r, 4], am, vmin=0, vmax=1)
        axes[r, 4].set_title(L(f"albedo MLP — {name}",
                               f"albedo MLP — {name}"), fontsize=9)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=140)
    return fig


def plot_3d_isosurface(occ_gt, alb_gt, occ_mlp, alb_mlp, out_path: str,
                       occ_thresh: float = 0.5):
    """用 matplotlib voxels() 画 3D, 仅在 res ≤ 32 时调用 (慢)"""
    res = occ_gt.shape[0]
    fig = plt.figure(figsize=(13, 6))

    def to_facecolors(occ, alb):
        # voxels() 期望 facecolors shape = (X, Y, Z, 4) or (X, Y, Z, 3)
        return np.clip(alb, 0, 1)

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    mask_g = occ_gt > 0.5
    ax1.voxels(mask_g, facecolors=to_facecolors(mask_g, alb_gt),
               edgecolor="none")
    ax1.set_title(L(f"GT voxel  {res}³", f"GT voxel  {res}³"))
    for ax in (ax1,):
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    mask_m = occ_mlp > occ_thresh
    ax2.voxels(mask_m, facecolors=to_facecolors(mask_m, alb_mlp),
               edgecolor="none")
    ax2.set_title(L(
        f"MLP voxel  {res}³  (thresh={occ_thresh:.2f})",
        f"MLP voxel  {res}³",
    ))
    ax2.set_xticks([]); ax2.set_yticks([]); ax2.set_zticks([])

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    return fig


# =====================================================================
# 3D 渲染对比: Mesh-GT trace / Voxel-GT trace / Voxel-MLP trace
# 同一个相机 + 光照, 唯一差别是 first-hit / 法线 / albedo 怎么算
# =====================================================================

class Camera:
    """简单 pinhole 相机"""

    def __init__(self, position, look_at, up, fov_deg, image_res):
        self.pos = np.asarray(position, dtype=np.float64)
        self.image_res = image_res
        f = np.asarray(look_at, dtype=np.float64) - self.pos
        f /= np.linalg.norm(f)
        r = np.cross(f, np.asarray(up, dtype=np.float64))
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        self.forward, self.right, self.up = f, r, u
        self.tan_half_fov = float(np.tan(np.deg2rad(fov_deg) * 0.5))

    def generate_rays(self) -> tuple[np.ndarray, np.ndarray]:
        res = self.image_res
        # NDC, x → right, y → up (但图像里 y 朝下显示, 用 origin='lower' 翻回)
        xs = (np.arange(res) + 0.5) / res * 2.0 - 1.0
        ys = (np.arange(res) + 0.5) / res * 2.0 - 1.0
        X, Y = np.meshgrid(xs, ys, indexing="xy")    # (res, res)
        d = (X[..., None] * self.tan_half_fov * self.right
             + Y[..., None] * self.tan_half_fov * self.up
             + self.forward)
        d = d.reshape(-1, 3)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        o = np.broadcast_to(self.pos, d.shape).copy()
        return o, d


# ---------- 3D batched DDA ----------

def _ray_aabb(
    origins: np.ndarray, dirs: np.ndarray,
    mins: np.ndarray, maxs: np.ndarray,
):
    """Slab test, returns (t_near, t_far). t_near 可能 < 0 (origin 在 AABB 内)."""
    inv = np.where(np.abs(dirs) < 1e-8, 1e10, 1.0 / dirs)
    t1 = (mins[None, :] - origins) * inv
    t2 = (maxs[None, :] - origins) * inv
    t_lo = np.minimum(t1, t2)
    t_hi = np.maximum(t1, t2)
    return t_lo.max(axis=1), t_hi.min(axis=1)


def dda_first_hit_3d_batch(
    origins: np.ndarray, dirs: np.ndarray, t_max: np.ndarray,
    occ_grid: np.ndarray, corner: np.ndarray, pitch: float,
    occ_thresh: float = 0.5,
    return_idx: bool = False,
):
    """3D 等距 ray marching (半 voxel 步长). 先 ray-AABB 找入口, 再沿 ray 步进.
    return_idx=True 时同时返回 hit voxel 的 (i,j,k) (未命中=−1)."""
    shape = np.asarray(occ_grid.shape)
    grid_extent = pitch * shape
    mins = corner.astype(np.float64)
    maxs = mins + grid_extent

    t_near, t_far = _ray_aabb(origins, dirs, mins, maxs)
    t = np.maximum(0.0, t_near)
    t_end = np.minimum(t_max, t_far)

    N = len(origins)
    hit_dist = t_max.astype(np.float64).copy()
    hit_idx = np.full((N, 3), -1, dtype=np.int64) if return_idx else None
    alive = (t_far > t_near) & (t < t_end)

    step_size = 0.5 * pitch
    diag = float(np.linalg.norm(grid_extent))
    n_steps = int(np.ceil(diag / step_size)) + 4

    for _ in range(n_steps):
        if not alive.any():
            break
        cur = origins + t[:, None] * dirs
        idx = np.floor((cur - corner) / pitch).astype(np.int64)
        idx = np.clip(idx, 0, shape - 1)
        occ = occ_grid[idx[:, 0], idx[:, 1], idx[:, 2]]
        hit_now = alive & (occ > occ_thresh)
        hit_dist[hit_now] = np.minimum(t[hit_now], t_max[hit_now])
        if return_idx:
            hit_idx[hit_now] = idx[hit_now]
        alive &= ~hit_now
        t += step_size
        alive &= (t < t_end)
    if return_idx:
        return hit_dist, hit_idx
    return hit_dist


def axis_aligned_face_normal(
    origins: np.ndarray, dirs: np.ndarray, hit_idx: np.ndarray,
    corner: np.ndarray, pitch: float,
) -> np.ndarray:
    """根据 ray + 命中 voxel 反推进入的轴对齐面.
    voxel 的 6 个面分别是 ±X / ±Y / ±Z, normal 是 axis-aligned, 渲染出来就是
    立方体感. hit_idx 必须 >= 0 (调用者已 filter 过 hit_mask)."""
    voxel_min = hit_idx.astype(np.float64) * pitch + corner
    voxel_max = voxel_min + pitch
    safe_dirs = np.where(np.abs(dirs) < 1e-8, 1e-8, dirs)
    entry_plane = np.where(dirs > 0, voxel_min, voxel_max)
    t_to_face = (entry_plane - origins) / safe_dirs
    axis = np.argmax(t_to_face, axis=1)
    normal = np.zeros_like(dirs)
    for a in range(3):
        m = (axis == a)
        normal[m, a] = -np.sign(dirs[m, a])
    return normal


def voxel_normals(
    hit_pos: np.ndarray, occ_grid: np.ndarray,
    corner: np.ndarray, pitch: float,
) -> np.ndarray:
    """从 occupancy 梯度估法线 (高 occ → 低 occ 指向外)"""
    shape = np.asarray(occ_grid.shape)
    idx = np.floor((hit_pos - corner) / pitch).astype(np.int64)
    idx = np.clip(idx, 1, shape - 2)
    g = np.zeros_like(hit_pos)
    for a in range(3):
        plus = idx.copy(); plus[:, a] += 1
        minus = idx.copy(); minus[:, a] -= 1
        g[:, a] = (occ_grid[plus[:, 0], plus[:, 1], plus[:, 2]]
                   - occ_grid[minus[:, 0], minus[:, 1], minus[:, 2]])
    n = -g
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(norm, 1e-6)


def voxel_albedo_at(
    hit_pos: np.ndarray, alb_grid: np.ndarray,
    corner: np.ndarray, pitch: float,
) -> np.ndarray:
    shape = np.asarray(alb_grid.shape[:3])
    idx = np.floor((hit_pos - corner) / pitch).astype(np.int64)
    idx = np.clip(idx, 0, shape - 1)
    return alb_grid[idx[:, 0], idx[:, 1], idx[:, 2]]


# =====================================================================
# GPU 加速路径 (PyTorch CUDA)
# 把 voxel 渲染 (主光线 + shadow + AO) 整条 pipeline 放到 GPU 上.
# 关键加速点:
#   - DDA 全 batch tensor (无 Python 循环步进的额外开销很小, 但每步是 GPU 并行)
#   - AO 把 ao_rays 个 secondary ray fuse 成一次 trace (N*ao_rays 条 ray)
#   - 主光线 / shadow / AO 都用同一个 dda_torch
# Mesh-GT 路径继续走 trimesh (BVH 在 CPU, 自己写 GPU BVH 工程量太大),
# 但通常只占总时间 1/3 左右.
# =====================================================================

_TORCH = None       # lazy import

def _torch():
    global _TORCH
    if _TORCH is None:
        import torch                          # noqa: WPS433
        _TORCH = torch
    return _TORCH


def _resolve_device(name: str) -> str:
    if name == "cpu":
        return "cpu"
    th = _torch()
    if name == "auto":
        return "cuda" if th.cuda.is_available() else "cpu"
    if name == "cuda":
        if not th.cuda.is_available():
            print("[device] 请求 cuda 但不可用, 回退 cpu")
            return "cpu"
        return "cuda"
    return "cpu"


def _ray_aabb_torch(origins, dirs, mins, maxs):
    th = _torch()
    inv = th.where(dirs.abs() < 1e-8, th.full_like(dirs, 1e10), 1.0 / dirs)
    t1 = (mins.unsqueeze(0) - origins) * inv
    t2 = (maxs.unsqueeze(0) - origins) * inv
    t_lo = th.minimum(t1, t2)
    t_hi = th.maximum(t1, t2)
    return t_lo.amax(dim=1), t_hi.amin(dim=1)


def dda_first_hit_3d_torch(
    origins, dirs, t_max,
    occ_grid, corner_t, pitch: float,
    occ_thresh: float = 0.5,
    return_idx: bool = False,
):
    """GPU 版 DDA. occ_grid 是 GPU 上的 (R,R,R) float tensor."""
    th = _torch()
    device = origins.device
    R = occ_grid.shape[0]
    shape_f = th.tensor([R, R, R], device=device, dtype=origins.dtype)
    grid_extent = pitch * shape_f
    mins = corner_t
    maxs = mins + grid_extent

    t_near, t_far = _ray_aabb_torch(origins, dirs, mins, maxs)
    t = th.clamp_min(t_near, 0.0)
    t_end = th.minimum(t_max, t_far)
    N = origins.shape[0]
    hit_dist = t_max.clone()
    hit_idx = (th.full((N, 3), -1, dtype=th.long, device=device)
               if return_idx else None)
    alive = (t_far > t_near) & (t < t_end)

    step_size = 0.5 * pitch
    diag = float(grid_extent.norm().item())
    n_steps = int(np.ceil(diag / step_size)) + 4
    upper = R - 1

    for _ in range(n_steps):
        if not bool(alive.any()):
            break
        cur = origins + t.unsqueeze(-1) * dirs
        idx = ((cur - mins) / pitch).floor().to(th.long).clamp_(0, upper)
        occ = occ_grid[idx[:, 0], idx[:, 1], idx[:, 2]]
        hit_now = alive & (occ > occ_thresh)
        if hit_now.any():
            hit_dist = th.where(hit_now, th.minimum(t, t_max), hit_dist)
            if return_idx:
                hit_idx = th.where(hit_now.unsqueeze(-1), idx, hit_idx)
        alive = alive & (~hit_now)
        t = t + step_size
        alive = alive & (t < t_end)

    if return_idx:
        return hit_dist, hit_idx
    return hit_dist


def axis_aligned_face_normal_torch(origins, dirs, hit_idx, corner_t,
                                   pitch: float):
    th = _torch()
    voxel_min = hit_idx.to(origins.dtype) * pitch + corner_t
    voxel_max = voxel_min + pitch
    safe = th.where(dirs.abs() < 1e-8, th.full_like(dirs, 1e-8), dirs)
    entry_plane = th.where(dirs > 0, voxel_min, voxel_max)
    t_to_face = (entry_plane - origins) / safe
    axis = t_to_face.argmax(dim=1)
    normal = th.zeros_like(dirs)
    sign = -th.sign(dirs.gather(1, axis.unsqueeze(-1))).squeeze(-1)
    normal.scatter_(1, axis.unsqueeze(-1), sign.unsqueeze(-1))
    return normal


def _camera_rays_torch(camera: "Camera", device: str, dtype):
    th = _torch()
    res = camera.image_res
    xs = (th.arange(res, device=device, dtype=dtype) + 0.5) / res * 2.0 - 1.0
    ys = (th.arange(res, device=device, dtype=dtype) + 0.5) / res * 2.0 - 1.0
    X, Y = th.meshgrid(xs, ys, indexing="xy")
    right = th.tensor(camera.right, device=device, dtype=dtype)
    up = th.tensor(camera.up, device=device, dtype=dtype)
    fwd = th.tensor(camera.forward, device=device, dtype=dtype)
    d = (X.unsqueeze(-1) * camera.tan_half_fov * right
         + Y.unsqueeze(-1) * camera.tan_half_fov * up + fwd)
    d = d.reshape(-1, 3)
    d = d / d.norm(dim=1, keepdim=True)
    o = th.tensor(camera.pos, device=device, dtype=dtype) \
        .unsqueeze(0).expand_as(d).contiguous()
    return o, d


def render_voxel_torch(
    camera: "Camera",
    occ_grid_np: np.ndarray, alb_grid_np: np.ndarray,
    corner: np.ndarray, pitch: float,
    light_dir: np.ndarray, light_color: np.ndarray,
    ao_rays: int, ao_radius: float, seed: int,
    tag: str, device: str,
) -> np.ndarray:
    """GPU 全流程 voxel 渲染. 输入仍是 numpy, 内部搬到 GPU, 出图回 numpy."""
    th = _torch()
    print(f"  rendering [{tag}] (GPU) ...", end=" ", flush=True)
    t0 = time.time()
    dtype = th.float32

    occ_t = th.as_tensor(occ_grid_np, device=device, dtype=dtype)
    alb_t = th.as_tensor(alb_grid_np, device=device, dtype=dtype)
    corner_t = th.as_tensor(corner, device=device, dtype=dtype)

    origins, dirs = _camera_rays_torch(camera, device, dtype)
    N = origins.shape[0]
    t_max = th.full((N,), 50.0, device=device, dtype=dtype)

    t_hit, hit_idx = dda_first_hit_3d_torch(
        origins, dirs, t_max, occ_t, corner_t, pitch, return_idx=True,
    )
    hit_mask = t_hit < t_max
    M = int(hit_mask.sum().item())

    img = th.empty((N, 3), device=device, dtype=dtype)
    sky_top = th.tensor([0.45, 0.55, 0.75], device=device, dtype=dtype)
    sky_bot = th.tensor([0.85, 0.80, 0.70], device=device, dtype=dtype)
    h_ = (dirs[:, 1] + 1.0) * 0.5
    img[:] = (sky_bot.unsqueeze(0)
              + h_.unsqueeze(-1) * (sky_top - sky_bot).unsqueeze(0)) * 0.6

    if M > 0:
        ori_h = origins[hit_mask]
        dir_h = dirs[hit_mask]
        hi = hit_idx[hit_mask]
        hp = ori_h + dir_h * t_hit[hit_mask].unsqueeze(-1)
        nv = axis_aligned_face_normal_torch(ori_h, dir_h, hi, corner_t, pitch)
        # 朝向相机
        nd = (nv * dir_h).sum(dim=1, keepdim=True)
        nv = th.where(nd > 0, -nv, nv)
        alb = alb_t[hi[:, 0], hi[:, 1], hi[:, 2]]

        light_color_t = th.as_tensor(light_color, device=device, dtype=dtype)
        ld = th.as_tensor(light_dir, device=device, dtype=dtype)
        ld = ld / ld.norm()
        n_dot_l = (nv @ ld).clamp_min(0)

        surf_off = 2.5 * pitch
        # Shadow ray
        sh_ori = hp + nv * surf_off
        sh_dir = ld.unsqueeze(0).expand(M, 3).contiguous()
        sh_tmax = th.full((M,), 20.0, device=device, dtype=dtype)
        sh_t = dda_first_hit_3d_torch(
            sh_ori, sh_dir, sh_tmax, occ_t, corner_t, pitch,
        )
        sh_vis = (sh_t >= 19.9).to(dtype)
        direct = alb * (n_dot_l * sh_vis).unsqueeze(-1) * light_color_t

        # AO: 一次性 batch 出 M*ao_rays 条 ray
        if ao_rays > 0:
            g = th.Generator(device=device).manual_seed(int(seed))
            d_ao = th.randn((M, ao_rays, 3), generator=g,
                            device=device, dtype=dtype)
            d_ao = d_ao / d_ao.norm(dim=-1, keepdim=True)
            dot = (d_ao * nv.unsqueeze(1)).sum(-1, keepdim=True)
            d_ao = th.where(dot < 0, -d_ao, d_ao)
            flat_d = d_ao.reshape(-1, 3)
            ao_ori = (hp + nv * surf_off).unsqueeze(1) \
                       .expand(-1, ao_rays, -1).reshape(-1, 3).contiguous()
            ao_tmax = th.full((M * ao_rays,), ao_radius,
                              device=device, dtype=dtype)
            t_ao = dda_first_hit_3d_torch(
                ao_ori, flat_d, ao_tmax, occ_t, corner_t, pitch,
            )
            ao = (t_ao >= ao_radius).to(dtype).reshape(M, ao_rays).mean(dim=1)
        else:
            ao = th.ones(M, device=device, dtype=dtype)

        ambient_color = th.tensor([0.55, 0.60, 0.75], device=device, dtype=dtype)
        ambient = alb * ao.unsqueeze(-1) * ambient_color.unsqueeze(0) * 0.45
        img[hit_mask] = (direct + ambient).clamp_min_(0.0)

    out = img.reshape(camera.image_res, camera.image_res, 3) \
             .detach().cpu().numpy().astype(np.float64)
    hit_pct = float(hit_mask.float().mean().item()) * 100
    print(f"{time.time() - t0:.1f}s  hit={hit_pct:.1f}%")
    return out


# ---------- Mesh ray cast (trimesh) ----------

def mesh_trace_first_hit(
    mesh: trimesh.Trimesh, origins: np.ndarray, dirs: np.ndarray,
    t_max: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (t_hit, tri_idx_at_hit). 未命中 t=t_max, tri=-1"""
    try:
        locs, ri, ti = mesh.ray.intersects_location(
            ray_origins=origins, ray_directions=dirs,
            multiple_hits=False,
        )
    except Exception:
        return t_max.astype(np.float64).copy(), \
               np.full(len(origins), -1, dtype=np.int64)
    t = t_max.astype(np.float64).copy()
    tri = np.full(len(origins), -1, dtype=np.int64)
    if len(ri) > 0:
        t_loc = np.linalg.norm(locs - origins[ri], axis=1)
        # 多 hit 时取最小 (multiple_hits=False 时应只有一个, 但保底)
        order = np.argsort(t_loc)
        ri_s, ti_s, t_loc_s = ri[order], ti[order], t_loc[order]
        better = t_loc_s < t[ri_s]
        ri_b, ti_b, t_b = ri_s[better], ti_s[better], t_loc_s[better]
        for k in range(len(ri_b)):                 # 处理同一 ray 多 hit
            r = ri_b[k]
            if t_b[k] < t[r]:
                t[r] = t_b[k]; tri[r] = ti_b[k]
    return t, tri


def mesh_trace_distance(
    mesh: trimesh.Trimesh, origins: np.ndarray, dirs: np.ndarray,
    t_max: np.ndarray,
) -> np.ndarray:
    """仅返回距离, 用于 shadow / AO"""
    t, _ = mesh_trace_first_hit(mesh, origins, dirs, t_max)
    return t


# ---------- 通用着色 ----------

def shade(
    image_res: int, hit_mask: np.ndarray, hp: np.ndarray, nv: np.ndarray,
    alb: np.ndarray, dirs: np.ndarray,
    trace_dist_fn,                              # (orig, dir, t_max) → t
    light_dir: np.ndarray, light_color: np.ndarray,
    ao_rays: int, ao_radius: float, seed: int,
    surface_offset: float = 1e-3,               # voxel 模式必须 ≥ pitch 避免自交
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((image_res * image_res, 3), dtype=np.float64)
    # Sky 渐变
    sky_top = np.array([0.45, 0.55, 0.75])
    sky_bot = np.array([0.85, 0.80, 0.70])
    h = (dirs[:, 1] + 1.0) * 0.5
    img[:] = sky_bot[None, :] + h[:, None] * (sky_top - sky_bot)[None, :]
    img *= 0.6

    if not hit_mask.any():
        return img.reshape(image_res, image_res, 3)

    M = int(hit_mask.sum())
    # 法线朝向相机
    nd = np.einsum("ij,ij->i", nv, dirs[hit_mask])
    nv = np.where(nd[:, None] > 0, -nv, nv)

    ld = light_dir / np.linalg.norm(light_dir)
    n_dot_l = np.maximum(0.0, nv @ ld)

    # Shadow ray (origin 偏移要 > pitch / triangle 自交容差)
    sh_ori = hp + nv * surface_offset
    sh_t = trace_dist_fn(
        sh_ori, np.broadcast_to(ld, sh_ori.shape).copy(),
        np.full(M, 20.0),
    )
    sh_vis = (sh_t >= 19.9).astype(np.float64)
    direct = alb * (n_dot_l * sh_vis)[:, None] * light_color[None, :]

    # AO
    ao = np.ones(M)
    if ao_rays > 0:
        ao_sum = np.zeros(M)
        for _ in range(ao_rays):
            d = rng.normal(size=(M, 3))
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            dot = np.einsum("ij,ij->i", d, nv)
            d = np.where(dot[:, None] < 0, -d, d)
            ao_ori = hp + nv * surface_offset
            t_ao = trace_dist_fn(ao_ori, d, np.full(M, ao_radius))
            ao_sum += (t_ao >= ao_radius).astype(np.float64)
        ao = ao_sum / ao_rays

    ambient_color = np.array([0.55, 0.60, 0.75])  # sky-blue tint
    ambient = alb * ao[:, None] * ambient_color[None, :] * 0.45

    img[hit_mask] = np.clip(direct + ambient, 0.0, None)
    return img.reshape(image_res, image_res, 3)


def render_voxel(
    camera: Camera,
    occ_grid: np.ndarray, alb_grid: np.ndarray,
    corner: np.ndarray, pitch: float,
    light_dir: np.ndarray, light_color: np.ndarray,
    ao_rays: int, ao_radius: float, seed: int,
    tag: str,
) -> np.ndarray:
    """Voxel 渲染: 用 axis-aligned face normal + per-voxel albedo, 看得到立方体感"""
    print(f"  rendering [{tag}] ...", end=" ", flush=True)
    t0 = time.time()
    origins, dirs = camera.generate_rays()
    t_max = np.full(len(origins), 50.0)
    t_hit, hit_idx = dda_first_hit_3d_batch(
        origins, dirs, t_max, occ_grid, corner, pitch, return_idx=True,
    )
    hit_mask = t_hit < t_max
    hp = (origins + dirs * t_hit[:, None])[hit_mask]

    if hit_mask.any():
        hi = hit_idx[hit_mask]
        nv = axis_aligned_face_normal(
            origins[hit_mask], dirs[hit_mask], hi, corner, pitch,
        )
        alb = alb_grid[hi[:, 0], hi[:, 1], hi[:, 2]]
    else:
        nv = np.zeros_like(hp); alb = np.zeros_like(hp)

    def trace_dist(o, d, tm):
        return dda_first_hit_3d_batch(o, d, tm, occ_grid, corner, pitch)

    img = shade(camera.image_res, hit_mask, hp, nv, alb, dirs,
                trace_dist, light_dir, light_color, ao_rays, ao_radius, seed,
                surface_offset=2.5 * pitch)
    print(f"{time.time() - t0:.1f}s  hit={hit_mask.mean()*100:.1f}%")
    return img


def render_mesh(
    camera: Camera, mesh: trimesh.Trimesh,
    light_dir: np.ndarray, light_color: np.ndarray,
    ao_rays: int, ao_radius: float, seed: int,
) -> np.ndarray:
    print(f"  rendering [Mesh-GT] ...", end=" ", flush=True)
    t0 = time.time()
    origins, dirs = camera.generate_rays()
    t_max = np.full(len(origins), 50.0)
    t_hit, tri = mesh_trace_first_hit(mesh, origins, dirs, t_max)
    hit_mask = tri >= 0
    hp = (origins + dirs * t_hit[:, None])[hit_mask]
    nv = mesh.face_normals[tri[hit_mask]]
    alb = procedural_albedo(hp)

    def trace_dist(o, d, tm):
        return mesh_trace_distance(mesh, o, d, tm)

    img = shade(camera.image_res, hit_mask, hp, nv, alb, dirs,
                trace_dist, light_dir, light_color, ao_rays, ao_radius, seed,
                surface_offset=1e-4)                # mesh 不需要大 offset
    print(f"{time.time() - t0:.1f}s  hit={hit_mask.mean()*100:.1f}%")
    return img


def tonemap_render(img: np.ndarray) -> np.ndarray:
    return 1.0 - np.exp(-img * 1.5)


def _extract_surface_voxels(occ_mask: np.ndarray) -> np.ndarray:
    """返回 occ_mask 中"表面"voxel: 自己为 True, 至少有一个 6-邻居为 False.
    这是 ray-tracing 实际能命中到的 voxel 集合, 通常 ~30-60% of solid voxels."""
    if occ_mask.dtype != bool:
        occ_mask = occ_mask.astype(bool)
    # pad with False, 检查每个 voxel 的 6 邻居
    p = np.pad(occ_mask, 1, constant_values=False)
    has_empty_neighbor = (
        ~p[:-2, 1:-1, 1:-1] | ~p[2:, 1:-1, 1:-1]
        | ~p[1:-1, :-2, 1:-1] | ~p[1:-1, 2:, 1:-1]
        | ~p[1:-1, 1:-1, :-2] | ~p[1:-1, 1:-1, 2:]
    )
    return occ_mask & has_empty_neighbor


# =====================================================================
# Main
# =====================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default="armadillo.obj",
                    help=f"mesh 文件名 (在 {ASSETS_DIR} 下). "
                         "armadillo/spot 等 watertight 模型直接 fill 即可; "
                         "bunny 等非 watertight 模型需配合 --cap-axis 1")
    ap.add_argument("--voxel-res", type=int, default=48,
                    help="MLP-bake/GT voxel grid 边长")
    ap.add_argument("--lookup-res", type=int, default=128,
                    help="预栅格化的 inside lookup 分辨率 (训练/采样用)")
    ap.add_argument("--cap-axis", type=int, default=-1,
                    help="非 watertight 的 mesh (如 bunny) 沿此轴封底; "
                         "默认 -1 = 关闭, watertight mesh 不需要")
    ap.add_argument("--hidden", type=int, default=None,
                    help="MLP hidden 宽度. None = 按 --voxel-res 自动选 "
                         "(粗体素用小 MLP, 细体素用大 MLP)")
    ap.add_argument("--layers", type=int, default=None,
                    help="MLP 隐藏层数. None = 自动")
    ap.add_argument("--freqs", type=int, default=None,
                    help="Fourier 频段数. None = 自动")
    ap.add_argument("--mlp-scale", type=float, default=1.0,
                    help="auto-size 后整体缩放 (≥1 增大容量, <1 减小)")
    ap.add_argument("--fourier-sigma", type=float, default=3.0)
    ap.add_argument("--mlp-steps", type=int, default=3000)
    ap.add_argument("--mlp-samples", type=int, default=40000,
                    help="离线训练采样点数")
    ap.add_argument("--mlp-batch", type=int, default=4096,
                    help="每步 mini-batch 大小")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--render-3d", action="store_true",
                    help="额外画 3D voxel matplotlib 视图 (仅 res ≤ 32 推荐)")
    # ----- 真实 3D 渲染对比 -----
    ap.add_argument("--render", action="store_true",
                    help="额外做 Mesh-GT / Voxel-GT / Voxel-MLP 3D 渲染对比")
    ap.add_argument("--image-res", type=int, default=96)
    ap.add_argument("--ao-rays", type=int, default=4)
    ap.add_argument("--ao-radius", type=float, default=0.4)
    ap.add_argument("--cam-azimuth", type=float, default=35.0,
                    help="相机方位角 (度)")
    ap.add_argument("--cam-elevation", type=float, default=15.0,
                    help="相机俯仰角 (度)")
    ap.add_argument("--cam-distance", type=float, default=3.0)
    ap.add_argument("--fov", type=float, default=35.0)
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cuda", "cpu"],
                    help="voxel 渲染加速后端. auto=有 CUDA 用 CUDA")
    ap.add_argument("--occ-thresh", type=float, default=0.5,
                    help="MLP occupancy 二值化阈值 (默认 0.5). "
                         "提高(如 0.7) 砍掉边缘过渡区, 防止 MLP voxel '变胖'; "
                         "降低则更宽松")
    ap.add_argument("--no-show", action="store_true",
                    help="只 savefig 不 plt.show(), 不阻塞 (脚本/自动测试用)")
    args = ap.parse_args()

    mesh_path = os.path.join(ASSETS_DIR, args.mesh)
    if not os.path.exists(mesh_path):
        raise FileNotFoundError(f"找不到 mesh: {mesh_path}")

    print(f"[Load] {mesh_path}")
    mesh = load_mesh_normalized(mesh_path)
    print(f"  vertices={len(mesh.vertices)}  faces={len(mesh.faces)}  "
          f"watertight={mesh.is_watertight}")

    lookup_res = max(args.voxel_res, args.lookup_res)
    print(f"\n[Build inside lookup] lookup_res={lookup_res}³  "
          f"cap_axis={args.cap_axis}")
    inside_lookup = FastInsideLookup(mesh, lookup_res, cap_axis=args.cap_axis)

    print(f"\n[Voxelize GT] {args.voxel_res}³")
    occ_gt, alb_gt = voxelize_gt(inside_lookup, args.voxel_res)

    # ---------- MLP 自动 sizing ----------
    auto_h, auto_l, auto_f = auto_size_mlp(args.voxel_res, args.mlp_scale)
    if args.hidden is None:
        args.hidden = auto_h
    if args.layers is None:
        args.layers = auto_l
    if args.freqs is None:
        args.freqs = auto_f
    est_params = estimate_mlp_params(args.hidden, args.layers, args.freqs)
    auto_tags = []
    if args.hidden == auto_h: auto_tags.append("hidden")
    if args.layers == auto_l: auto_tags.append("layers")
    if args.freqs  == auto_f: auto_tags.append("freqs")
    auto_note = ("auto[" + ",".join(auto_tags) + "]") if auto_tags else "manual"
    print(f"\n[MLP sizing] voxel-res={args.voxel_res} → "
          f"hidden={args.hidden} layers={args.layers} freqs={args.freqs}  "
          f"({auto_note}, scale={args.mlp_scale:.2f})  "
          f"≈ {est_params} params ≈ {est_params*4/1024:.1f} KB")

    print(f"\n[Train MLP] hidden={args.hidden} layers={args.layers} "
          f"freqs={args.freqs} steps={args.mlp_steps} "
          f"samples={args.mlp_samples} batch={args.mlp_batch}")
    mlp = train_mesh_mlp_3d(
        inside_lookup,
        hidden=args.hidden, layers=args.layers, freqs=args.freqs,
        fourier_sigma=args.fourier_sigma,
        steps=args.mlp_steps, n_samples=args.mlp_samples,
        batch=args.mlp_batch, seed=args.seed,
    )

    print(f"\n[Bake] MLP → voxel {args.voxel_res}³")
    occ_mlp, alb_mlp = bake_voxel_from_mlp(mlp, args.voxel_res)

    # ---------- 评估 ----------
    thresh = float(args.occ_thresh)
    occ_l1 = float(np.mean(np.abs(occ_mlp - occ_gt)))
    occ_bin_err = float(np.mean((occ_mlp > thresh) != (occ_gt > 0.5)))
    mask_in = occ_gt > 0.5
    if mask_in.any():
        alb_l1 = float(np.mean(np.abs(alb_mlp[mask_in] - alb_gt[mask_in])))
    else:
        alb_l1 = 0.0

    n_mlp_voxels = int((occ_mlp > thresh).sum())
    n_gt_voxels = int(mask_in.sum())
    fatness = n_mlp_voxels / max(n_gt_voxels, 1)

    voxel_floats_dense = args.voxel_res ** 3 * 4
    voxel_floats_sparse = int(mask_in.sum()) * 4               # 仅内部 voxel
    ratio_dense = voxel_floats_dense / max(mlp["n_params"], 1)
    ratio_sparse = voxel_floats_sparse / max(mlp["n_params"], 1)

    print(f"\n[Eval]")
    print(f"  occ L1 = {occ_l1:.4f}")
    print(f"  binary err (occ>{thresh:.2f} 不一致) = {occ_bin_err * 100:.2f}%")
    print(f"  albedo L1 (仅 GT 内点) = {alb_l1:.4f}")
    print(f"  MLP 有效 voxel = {n_mlp_voxels} / GT = {n_gt_voxels}  "
          f"→ fatness = {fatness:.2f}×  "
          f"({'胖' if fatness > 1.05 else '瘦' if fatness < 0.95 else 'OK'})")
    print(f"  存储: MLP {mlp['n_params']} floats vs "
          f"dense voxel {voxel_floats_dense} floats  → 压缩 {ratio_dense:.1f}×")
    print(f"        (vs sparse-only-inside {voxel_floats_sparse} "
          f"floats → 压缩 {ratio_sparse:.1f}×)")

    # ---------- 出图 ----------
    suptitle = L(
        f"3D per-mesh MLP encoding — {args.mesh}  |  "
        f"voxel={args.voxel_res}³  hidden={args.hidden}  layers={args.layers}  "
        f"freqs={args.freqs}  occ-thresh={thresh:.2f}  |  "
        f"MLP {mlp['n_params']} floats  vs  dense voxel "
        f"{voxel_floats_dense} floats  (压缩 {ratio_dense:.1f}×)  |  "
        f"occ L1={occ_l1:.3f}  binary err={occ_bin_err*100:.2f}%  "
        f"albedo L1={alb_l1:.3f}  fatness={fatness:.2f}×",
        f"3D per-mesh MLP encoding — {args.mesh}",
    )

    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_slice = os.path.join(out_dir, "result_neural_mesh_3d.png")
    plot_slices(occ_gt, alb_gt, occ_mlp, alb_mlp, suptitle, out_slice)
    print(f"\n已保存切片对比图: {out_slice}")

    if args.render_3d and args.voxel_res <= 32:
        out_3d = os.path.join(out_dir, "result_neural_mesh_3d_voxels.png")
        plot_3d_isosurface(occ_gt, alb_gt, occ_mlp, alb_mlp, out_3d,
                           occ_thresh=args.occ_thresh)
        print(f"已保存 3D voxel 视图: {out_3d}")
    elif args.render_3d:
        print(f"(跳过 3D voxel 视图: res={args.voxel_res} 太大, 用 --voxel-res ≤ 32)")

    # ------------------------------------------------------------------
    # 3D 渲染对比: Mesh-GT / Voxel-GT / Voxel-MLP
    # GT 和 MLP 使用同一 voxel_res, 先显式生成 sparse 数据再渲染
    # ------------------------------------------------------------------
    if args.render:
        print(f"\n[Sparse voxel data] @ {args.voxel_res}³  "
              f"voxel size = {2.0/args.voxel_res:.4f} (世界单位)")

        # 同一个坐标系: voxel [0,0,0] 的左下角 corner = (-1, -1, -1), pitch = 2/res
        voxel_pitch = 2.0 / args.voxel_res
        voxel_corner = np.array([-1.0, -1.0, -1.0])

        # ----- GT sparse voxel: solid (mesh 内部所有 voxel) -----
        gt_mask = occ_gt > 0.5                                 # (res, res, res) bool
        gt_idx = np.argwhere(gt_mask)
        gt_alb = alb_gt[gt_mask]
        n_gt_solid = len(gt_idx)

        # GT surface-only: solid voxel 中, 至少有一个 26 邻居是空的 = 表面 voxel
        # ray-tracing 时只有表面 voxel 会被 ray 直接命中
        gt_surface = _extract_surface_voxels(gt_mask)
        n_gt_surface = int(gt_surface.sum())

        # ----- MLP sparse voxel (同样区分 solid / surface) -----
        mlp_mask = occ_mlp > thresh
        mlp_idx = np.argwhere(mlp_mask)
        mlp_alb = alb_mlp[mlp_mask]
        n_mlp_solid = len(mlp_idx)
        n_mlp_surface = int(_extract_surface_voxels(mlp_mask).sum())

        # ----- 存储估算 -----
        bits_per_dim = max(1, int(np.ceil(np.log2(max(args.voxel_res, 2)))))
        idx_bytes = 3 * bits_per_dim / 8                       # 紧凑索引
        alb_bytes = 3                                          # uint8 RGB
        bytes_per_voxel = idx_bytes + alb_bytes

        gt_solid_kb = n_gt_solid * bytes_per_voxel / 1024
        gt_surf_kb = n_gt_surface * bytes_per_voxel / 1024
        mlp_solid_kb = n_mlp_solid * bytes_per_voxel / 1024
        mlp_surf_kb = n_mlp_surface * bytes_per_voxel / 1024
        mlp_only_kb = mlp["n_params"] * 4 / 1024               # MLP 自己, float32
        dense_kb = args.voxel_res ** 3 * 4 / 1024              # dense uint8 occ+rgb
        mesh_storage_kb = (
            len(mesh.vertices) * 3 * 4 + len(mesh.faces) * 3 * 4
        ) / 1024

        print(f"  原始 mesh:                       ~{mesh_storage_kb:>8.1f} KB  "
              f"({len(mesh.vertices)} verts + {len(mesh.faces)} tris)")
        print(f"  Dense voxel grid ({args.voxel_res}³):  "
              f"~{dense_kb:>8.1f} KB  (uint8 occ+rgb, 全部 voxel)")
        print(f"  GT  sparse-solid :   {n_gt_solid:>6d} v   "
              f"~{gt_solid_kb:>7.1f} KB  (mesh 内部所有 voxel)")
        print(f"  GT  sparse-surface:  {n_gt_surface:>6d} v   "
              f"~{gt_surf_kb:>7.1f} KB  (只保留表面壳, 实际 trace 用)")
        print(f"  MLP sparse-solid :   {n_mlp_solid:>6d} v   "
              f"~{mlp_solid_kb:>7.1f} KB")
        print(f"  MLP sparse-surface:  {n_mlp_surface:>6d} v   "
              f"~{mlp_surf_kb:>7.1f} KB")
        print(f"  MLP 权重:                        "
              f"~{mlp_only_kb:>8.1f} KB  ({mlp['n_params']} float32)")
        print(f"  -> MLP 权重 vs GT sparse-solid:    "
              f"{gt_solid_kb / max(mlp_only_kb, 0.001):.1f}× 压缩")
        print(f"  -> MLP 权重 vs GT sparse-surface:  "
              f"{gt_surf_kb / max(mlp_only_kb, 0.001):.1f}× 压缩  (更公平的对比)")

        # 兼容下面 figure 用的变量名
        n_gt = n_gt_solid; n_mlp = n_mlp_solid
        gt_storage_kb = gt_solid_kb; mlp_storage_kb = mlp_solid_kb

        # ----- 摆相机 / 光照 -----
        device = _resolve_device(args.device)
        print(f"\n[Render] image_res={args.image_res}² ao={args.ao_rays} "
              f"radius={args.ao_radius}  voxel-backend={device}")
        az = np.deg2rad(args.cam_azimuth)
        el = np.deg2rad(args.cam_elevation)
        cam_pos = args.cam_distance * np.array([
            np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az),
        ])
        camera = Camera(
            position=cam_pos, look_at=(0, 0, 0), up=(0, 1, 0),
            fov_deg=args.fov, image_res=args.image_res,
        )
        light_dir = np.array([0.6, 0.7, 0.4])
        light_color = np.array([1.0, 0.95, 0.85]) * 1.4

        # 把 sparse 数据"还原"成 dense grid 给 DDA 用 (实际部署可用 hash/octree)
        occ_gt_bin = gt_mask.astype(np.float64)
        occ_mlp_bin = mlp_mask.astype(np.float64)

        img_mesh = render_mesh(
            camera, mesh,
            light_dir=light_dir, light_color=light_color,
            ao_rays=args.ao_rays, ao_radius=args.ao_radius, seed=args.seed,
        )
        if device == "cuda":
            img_vgt = render_voxel_torch(
                camera, occ_gt_bin, alb_gt,
                corner=voxel_corner, pitch=voxel_pitch,
                light_dir=light_dir, light_color=light_color,
                ao_rays=args.ao_rays, ao_radius=args.ao_radius, seed=args.seed,
                tag=f"Voxel-GT  ({args.voxel_res}³, {n_gt} sparse)",
                device=device,
            )
            img_vml = render_voxel_torch(
                camera, occ_mlp_bin, alb_mlp,
                corner=voxel_corner, pitch=voxel_pitch,
                light_dir=light_dir, light_color=light_color,
                ao_rays=args.ao_rays, ao_radius=args.ao_radius, seed=args.seed,
                tag=f"Voxel-MLP ({args.voxel_res}³, {n_mlp} sparse)",
                device=device,
            )
        else:
            img_vgt = render_voxel(
                camera, occ_gt_bin, alb_gt,
                corner=voxel_corner, pitch=voxel_pitch,
                light_dir=light_dir, light_color=light_color,
                ao_rays=args.ao_rays, ao_radius=args.ao_radius, seed=args.seed,
                tag=f"Voxel-GT  ({args.voxel_res}³, {n_gt} sparse)",
            )
            img_vml = render_voxel(
                camera, occ_mlp_bin, alb_mlp,
                corner=voxel_corner, pitch=voxel_pitch,
                light_dir=light_dir, light_color=light_color,
                ao_rays=args.ao_rays, ao_radius=args.ao_radius, seed=args.seed,
                tag=f"Voxel-MLP ({args.voxel_res}³, {n_mlp} sparse)",
            )

        # Tonemap + 误差
        t_mesh = tonemap_render(img_mesh)
        t_vgt = tonemap_render(img_vgt)
        t_vml = tonemap_render(img_vml)
        rmse_vgt = float(np.sqrt(np.mean((t_vgt - t_mesh) ** 2)))
        rmse_vml = float(np.sqrt(np.mean((t_vml - t_mesh) ** 2)))
        rmse_vml_vs_vgt = float(np.sqrt(np.mean((t_vml - t_vgt) ** 2)))
        print(f"\n  tonemap RMSE vs Mesh-GT:  "
              f"Voxel-GT={rmse_vgt:.4f}  Voxel-MLP={rmse_vml:.4f}")
        print(f"  RMSE Voxel-MLP vs Voxel-GT (隔离 MLP 误差): "
              f"{rmse_vml_vs_vgt:.4f}")

        # 出图
        fig_r, axes_r = plt.subplots(2, 4, figsize=(20, 10))
        fig_r.suptitle(L(
            f"3D 渲染对比 — {args.mesh}  |  image={args.image_res}²  "
            f"ao={args.ao_rays}  |  voxel={args.voxel_res}³ "
            f"(voxel size={voxel_pitch:.3f})  |  "
            f"GT sparse={n_gt}  MLP sparse={n_mlp}  |  "
            f"MLP weights={mlp_only_kb:.1f} KB  vs GT sparse={gt_storage_kb:.1f} KB",
            f"3D rendering compare — {args.mesh}",
        ), fontsize=10)

        for ax, img, title in zip(
            axes_r[0],
            [t_mesh, t_vgt, t_vml, np.abs(t_vml - t_mesh).mean(axis=2)],
            [
                L("Mesh-GT (ray-mesh)", "Mesh-GT (ray-mesh)"),
                L(f"Voxel-GT  RMSE={rmse_vgt:.4f}",
                  f"Voxel-GT  RMSE={rmse_vgt:.4f}"),
                L(f"Voxel-MLP  RMSE={rmse_vml:.4f}",
                  f"Voxel-MLP  RMSE={rmse_vml:.4f}"),
                L("|Voxel-MLP − Mesh-GT|", "|Voxel-MLP − Mesh-GT|"),
            ],
        ):
            if img.ndim == 2:
                im = ax.imshow(img, origin="lower", cmap="hot",
                               vmin=0, vmax=float(max(img.max(), 1e-3)))
                plt.colorbar(im, ax=ax, fraction=0.046)
            else:
                ax.imshow(np.clip(img, 0, 1), origin="lower")
            ax.set_title(title, fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])

        # 第二行: voxel 自身差异 + 局部放大
        diff_vgt = np.abs(t_vgt - t_mesh).mean(axis=2)
        diff_vml = np.abs(t_vml - t_mesh).mean(axis=2)
        diff_vml_vs_vgt = np.abs(t_vml - t_vgt).mean(axis=2)
        for ax, img, title, cmap in [
            (axes_r[1, 0], diff_vgt,
             L(f"|Voxel-GT − Mesh-GT|  mean={diff_vgt.mean():.3f}",
               "|Voxel-GT − Mesh-GT|"), "hot"),
            (axes_r[1, 1], diff_vml,
             L(f"|Voxel-MLP − Mesh-GT|  mean={diff_vml.mean():.3f}",
               "|Voxel-MLP − Mesh-GT|"), "hot"),
            (axes_r[1, 2], diff_vml_vs_vgt,
             L(f"|Voxel-MLP − Voxel-GT|  mean={diff_vml_vs_vgt.mean():.3f}",
               "|Voxel-MLP − Voxel-GT|  (隔离 MLP 误差)"), "hot"),
        ]:
            im = ax.imshow(img, origin="lower", cmap=cmap,
                           vmin=0, vmax=float(max(img.max(), 1e-3)))
            plt.colorbar(im, ax=ax, fraction=0.046)
            ax.set_title(title, fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
        axes_r[1, 3].axis("off")
        stats_text = L(
            f"voxel size  = {voxel_pitch:.4f}\n"
            f"grid edge   = {args.voxel_res}\n\n"
            f"GT sparse   = {n_gt} voxels\n"
            f"            ~ {gt_storage_kb:.1f} KB\n"
            f"MLP sparse  = {n_mlp} voxels\n"
            f"            ~ {mlp_storage_kb:.1f} KB\n\n"
            f"MLP weights = {mlp['n_params']} floats\n"
            f"            ~ {mlp_only_kb:.1f} KB\n\n"
            f"Mesh:       ~ {mesh_storage_kb:.1f} KB\n\n"
            f"MLP vs GT sparse:\n"
            f"  {gt_storage_kb / max(mlp_only_kb, 0.001):.1f}x compress\n\n"
            f"binary err: {occ_bin_err*100:.2f}%\n"
            f"albedo L1:  {alb_l1:.3f}",
            "stats",
        )
        axes_r[1, 3].text(0.02, 0.5, stats_text, fontsize=9, va="center")

        fig_r.tight_layout(rect=[0, 0, 1, 0.95])
        out_render = os.path.join(out_dir, "result_neural_mesh_3d_render.png")
        fig_r.savefig(out_render, dpi=140)
        print(f"已保存渲染对比图: {out_render}")

    backend = matplotlib.get_backend().lower()
    if backend == "agg" or args.no_show:
        plt.close("all")
    else:
        plt.show()


def _build_albedo_grid_from_inside(lookup: "FastInsideLookup") -> np.ndarray:
    """给 voxel-GT 渲染用: 在 lookup grid 的 inside voxel 中心算 procedural albedo"""
    shape = lookup.matrix.shape
    alb = np.zeros(shape + (3,), dtype=np.float64)
    idx = np.argwhere(lookup.matrix)
    if len(idx) == 0:
        return alb
    centers = (idx + 0.5) * lookup.pitch + lookup.corner
    alb_vals = procedural_albedo(centers)
    alb[idx[:, 0], idx[:, 1], idx[:, 2]] = alb_vals
    return alb


if __name__ == "__main__":
    main()
