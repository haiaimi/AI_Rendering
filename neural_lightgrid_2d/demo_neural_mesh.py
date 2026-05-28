"""
neural_mesh_voxel_2d  —— 2D 原型: per-mesh MLP 编码 → runtime bake voxel → voxel trace GI

要验证的 pipeline:
  1. 离线: 每个 primitive (相当于 mesh) 训练一个小 MLP
         input  : local_pos ∈ [-1, 1]²
         output : (occupancy, albedo_r, albedo_g, albedo_b)
  2. Runtime: 把场景里每个 mesh 的 MLP 在它的 world AABB 范围内 bake
         成 sparse world voxel grid
  3. Trace : 2D DDA ray-marching 在 world voxel 中检测遮挡 / 采样 albedo
  4. 渲染 : 直接光 (带阴影) + 简单 AO

输出三路对比:
  GT          : 直接 ray-primitive intersection (基线)
  Voxel-GT    : 用 GT 几何 rasterize 出来的 voxel 做 trace (隔离 voxel 离散误差)
  Voxel-MLP   : 用 per-mesh MLP bake 出来的 voxel 做 trace (你的方案)

用法:
  python demo_neural_mesh.py                            # 默认
  python demo_neural_mesh.py --voxel-res 96 --ao-rays 0 # 关 AO, 只看直接光阴影
  python demo_neural_mesh.py --mlp-steps 3000 --hidden 32
"""

from __future__ import annotations

import argparse
import os
import numpy as np

# 复用 demo.py 的 backend / 字体 / MLP 工具
import demo  # noqa: F401  (副作用: 选 backend, 注册 CJK 字体)
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

L = demo.L


# =====================================================================
# Primitive 抽象: 每个 primitive 都有一个 local 坐标系 (中心 + half extents)
# local_pos ∈ [-1, 1]^2 是 MLP 的输入范围。
# =====================================================================

class Primitive:
    name: str = "primitive"

    def __init__(self, center, half, albedo):
        self.center = np.array(center, dtype=np.float64)
        self.half = np.array(half, dtype=np.float64)
        self.albedo = np.array(albedo, dtype=np.float64)

    # ----- 坐标变换 -----
    def world_to_local(self, p: np.ndarray) -> np.ndarray:
        return (p - self.center) / self.half

    def local_to_world(self, lp: np.ndarray) -> np.ndarray:
        return lp * self.half + self.center

    # ----- GT geometry 查询 (子类实现) -----
    def inside_local(self, lp: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def sample_albedo_local(self, lp: np.ndarray) -> np.ndarray:
        """允许 albedo 随 local pos 变化, 让 MLP 学到一点纹理细节"""
        # base 颜色 + 简单 cos 调制, 像有点 "纹理"
        base = self.albedo[None, :]  # (1, 3)
        mod = 1.0 + 0.25 * np.cos(2.5 * lp[..., 0:1]) * np.cos(2.5 * lp[..., 1:2])
        return base * mod  # (N, 3)

    # ----- 用于 GT trace 的世界空间 ray-primitive intersection -----
    def ray_hit_world(
        self, origin: np.ndarray, direction: np.ndarray, t_max: float,
    ) -> float:
        """返回最近命中距离 t (∈ (0, t_max])，未命中返回 t_max"""
        raise NotImplementedError


class Circle(Primitive):
    name = "circle"

    def __init__(self, center, radius, albedo):
        super().__init__(center, [radius, radius], albedo)
        self.radius = float(radius)

    def inside_local(self, lp: np.ndarray) -> np.ndarray:
        return (lp[..., 0] ** 2 + lp[..., 1] ** 2) <= 1.0

    def ray_hit_world(self, origin, direction, t_max):
        oc = origin - self.center
        b = float(direction @ oc)
        c = float(oc @ oc - self.radius ** 2)
        disc = b * b - c
        if disc < 0:
            return t_max
        sq = np.sqrt(disc)
        for t in (-b - sq, -b + sq):
            if 1e-4 < t < t_max:
                return t
        return t_max


class Rect(Primitive):
    name = "rect"

    def inside_local(self, lp: np.ndarray) -> np.ndarray:
        return (np.abs(lp[..., 0]) <= 1.0) & (np.abs(lp[..., 1]) <= 1.0)

    def ray_hit_world(self, origin, direction, t_max):
        # AABB slab test in world space
        mins = self.center - self.half
        maxs = self.center + self.half
        t_near = -np.inf
        t_far = np.inf
        for a in range(2):
            if abs(direction[a]) < 1e-8:
                if origin[a] < mins[a] or origin[a] > maxs[a]:
                    return t_max
                continue
            inv = 1.0 / direction[a]
            t0 = (mins[a] - origin[a]) * inv
            t1 = (maxs[a] - origin[a]) * inv
            if t0 > t1:
                t0, t1 = t1, t0
            t_near = max(t_near, t0)
            t_far = min(t_far, t1)
            if t_near > t_far:
                return t_max
        if 1e-4 < t_near < t_max:
            return t_near
        return t_max


def point_inside_any_world(scene: list[Primitive], P: np.ndarray) -> np.ndarray:
    """world point P (N, 2) 是否在任意 primitive 内部"""
    mask = np.zeros(len(P), dtype=bool)
    for prim in scene:
        lp = prim.world_to_local(P)
        mask |= prim.inside_local(lp)
    return mask


def sample_albedo_world(scene: list[Primitive], P: np.ndarray) -> np.ndarray:
    """world point P (N, 2) 在所属 primitive 内的 albedo. 未命中返回 0."""
    out = np.zeros((len(P), 3), dtype=np.float64)
    hit = np.zeros(len(P), dtype=bool)
    for prim in scene:
        lp = prim.world_to_local(P)
        m = prim.inside_local(lp) & (~hit)
        if not m.any():
            continue
        out[m] = prim.sample_albedo_local(lp[m])
        hit |= m
    return out


# =====================================================================
# Per-mesh MLP: 训练 + 推理
# 输入 : local pos (Fourier encoded)
# 输出 : (occ_logit, r, g, b)
# 训练目标 occ ∈ {0, 1}, r/g/b ∈ [0, 1] (primitive 外随便, mask 掉)
# =====================================================================

def train_mesh_mlp(
    prim: Primitive,
    hidden: int = 16,
    layers: int = 2,
    freqs: int = 4,
    fourier_sigma: float = 2.0,
    steps: int = 2000,
    n_samples: int = 2000,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    freqs_arr = demo._make_fourier_freqs(freqs, sigma=fourier_sigma)

    # 在 local AABB 略外扩采样, 让边界处也有 "outside" 负样本
    lp = rng.uniform(-1.15, 1.15, size=(n_samples, 2))
    occ = prim.inside_local(lp).astype(np.float64)              # (N,)
    alb = prim.sample_albedo_local(lp)                          # (N, 3)
    y = np.concatenate([occ[:, None], alb], axis=1)             # (N, 4)

    if freqs > 0:
        X = demo._fourier_encode(lp, freqs_arr)
        in_dim = 4 * freqs
    else:
        X = lp
        in_dim = 2
    out_dim = 4

    net = demo._init_mlp(in_dim, hidden, out_dim, layers, rng)
    state = demo._init_adam_state(net)
    N = max(1, len(y))

    lr = 0.005
    loss = float("inf")
    for step in range(steps):
        progress = step / max(1, steps - 1)
        cur_lr = lr * (0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * progress)))
        out, zs, acts = demo._mlp_forward(net, X)
        err = out - y
        loss = float(np.mean(err * err))
        if loss < 1e-8:
            break
        grads = demo._mlp_backward(net, zs, acts, 2 * err / N)
        demo._mlp_apply_grads_adam(net, grads, state, cur_lr, t=step + 1)

    n_params = demo.count_mlp_params(net)
    return {
        "layers": net,
        "fourier_freqs": freqs_arr,
        "loss": loss,
        "n_params": n_params,
    }


def eval_mesh_mlp_batch(mlp: dict, lp: np.ndarray) -> np.ndarray:
    Xe = demo._maybe_encode(mlp, lp.astype(np.float64))
    out, _, _ = demo._mlp_forward(mlp["layers"], Xe)
    return out  # (N, 4)


# =====================================================================
# 把 mesh 烘焙到 world voxel grid
# world_occ      : (W, W)        float in [0, 1]
# world_albedo   : (W, W, 3)
# 多个 mesh 重叠时取 max occupancy 对应的 albedo
# =====================================================================

def bake_voxel_from_mlp(
    scene: list[Primitive], mlps: list[dict],
    world_res: int, world_size: float,
) -> tuple[np.ndarray, np.ndarray]:
    occ = np.zeros((world_res, world_res), dtype=np.float64)
    albedo = np.zeros((world_res, world_res, 3), dtype=np.float64)
    voxel_size = world_size / world_res

    for prim, mlp in zip(scene, mlps):
        mins = prim.center - prim.half
        maxs = prim.center + prim.half
        i0 = max(0, int(np.floor(mins[0] / voxel_size)))
        i1 = min(world_res, int(np.ceil(maxs[0] / voxel_size)) + 1)
        j0 = max(0, int(np.floor(mins[1] / voxel_size)))
        j1 = min(world_res, int(np.ceil(maxs[1] / voxel_size)) + 1)
        if i1 <= i0 or j1 <= j0:
            continue

        # 收集这些 world voxel 中心, 转 local, 一次性 MLP 求值
        ii, jj = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1))
        wx = (ii + 0.5) * voxel_size
        wy = (jj + 0.5) * voxel_size
        wp = np.stack([wx.ravel(), wy.ravel()], axis=1)
        lp = prim.world_to_local(wp)
        out = eval_mesh_mlp_batch(mlp, lp)
        occ_loc = np.clip(out[:, 0], 0.0, 1.0).reshape(jj.shape)
        alb_loc = np.clip(out[:, 1:4], 0.0, 1.0).reshape(*jj.shape, 3)

        # 写入 (覆盖更高 occupancy 的 voxel)
        block_occ = occ[j0:j1, i0:i1]
        block_alb = albedo[j0:j1, i0:i1]
        update = occ_loc > block_occ
        block_occ[update] = occ_loc[update]
        block_alb[update] = alb_loc[update]
        occ[j0:j1, i0:i1] = block_occ
        albedo[j0:j1, i0:i1] = block_alb

    return occ, albedo


def bake_voxel_from_gt(
    scene: list[Primitive], world_res: int, world_size: float,
) -> tuple[np.ndarray, np.ndarray]:
    voxel_size = world_size / world_res
    ii, jj = np.meshgrid(np.arange(world_res), np.arange(world_res))
    wx = (ii + 0.5) * voxel_size
    wy = (jj + 0.5) * voxel_size
    P = np.stack([wx.ravel(), wy.ravel()], axis=1)

    occ = np.zeros((world_res, world_res), dtype=np.float64)
    albedo = np.zeros((world_res, world_res, 3), dtype=np.float64)
    for prim in scene:
        lp = prim.world_to_local(P)
        mask = prim.inside_local(lp)
        if not mask.any():
            continue
        alb = prim.sample_albedo_local(lp[mask])
        flat_occ = occ.ravel()
        flat_alb = albedo.reshape(-1, 3)
        update = mask & (flat_occ < 1.0)
        flat_occ[update] = 1.0
        flat_alb[update] = alb
    return occ, albedo


# =====================================================================
# 2D ray-marching (batched, sample-based)
# 对所有 ray 一次性步进, 等间距采样 voxel grid, 找第一个命中点。
# 比 per-ray Amanatides DDA 慢一点但 numpy 矢量化后整体快几十倍。
# =====================================================================

def dda_first_hit_batch(
    origins: np.ndarray, dirs: np.ndarray, t_max: np.ndarray,
    occ_grid: np.ndarray, world_size: float,
    occ_thresh: float = 0.5,
) -> np.ndarray:
    """origins/dirs: (N, 2);  t_max: (N,);  返回 (N,) 首次命中距离"""
    W = occ_grid.shape[0]
    voxel_size = world_size / W
    step_size = 0.5 * voxel_size                 # 半 voxel 步长, 避免漏穿过
    n_steps = int(np.ceil((world_size * 1.5) / step_size))

    N = len(origins)
    t = np.zeros(N, dtype=np.float64)
    hit_dist = t_max.astype(np.float64).copy()
    alive = np.ones(N, dtype=bool)

    for _ in range(n_steps):
        if not alive.any():
            break
        cur = origins + t[:, None] * dirs
        out_world = (
            (cur[:, 0] < 0) | (cur[:, 0] >= world_size)
            | (cur[:, 1] < 0) | (cur[:, 1] >= world_size)
        )
        # 出界的或超过 t_max 的, 标记 done (不命中)
        finish_miss = alive & (out_world | (t >= t_max))
        alive &= ~finish_miss

        if alive.any():
            vi = np.clip((cur[:, 0] / voxel_size).astype(int), 0, W - 1)
            vj = np.clip((cur[:, 1] / voxel_size).astype(int), 0, W - 1)
            occ_here = occ_grid[vj, vi]
            hit_now = alive & (occ_here > occ_thresh)
            hit_dist[hit_now] = np.minimum(t[hit_now], t_max[hit_now])
            alive &= ~hit_now

        t += step_size
    return hit_dist


def gt_first_hit_batch(
    scene: list[Primitive],
    origins: np.ndarray, dirs: np.ndarray, t_max: np.ndarray,
) -> np.ndarray:
    """逐 primitive 算 closest hit, 返回 (N,)"""
    best = t_max.astype(np.float64).copy()
    for prim in scene:
        if isinstance(prim, Circle):
            oc = origins - prim.center
            b = (dirs * oc).sum(axis=1)
            c = (oc * oc).sum(axis=1) - prim.radius ** 2
            disc = b * b - c
            valid = disc >= 0
            sq = np.zeros_like(disc)
            sq[valid] = np.sqrt(disc[valid])
            for sign in (-1, 1):
                t = -b + sign * sq
                mask = valid & (t > 1e-4) & (t < best)
                best = np.where(mask, t, best)
        elif isinstance(prim, Rect):
            mins = prim.center - prim.half
            maxs = prim.center + prim.half
            inv = np.where(np.abs(dirs) < 1e-8, 1e8, 1.0 / dirs)
            t0 = (mins - origins) * inv
            t1 = (maxs - origins) * inv
            tn = np.minimum(t0, t1).max(axis=1)
            tf = np.maximum(t0, t1).min(axis=1)
            mask = (tn <= tf) & (tn > 1e-4) & (tn < best)
            best = np.where(mask, tn, best)
    return best


# =====================================================================
# 渲染: 每像素 = 直接光 (带阴影) + 漫反射 AO (一阶间接漫反射)
# 三种方案唯一差别就是 trace_batch 怎么算 first-hit
# =====================================================================

def render(
    image_res: int, world_size: float,
    light_pos: np.ndarray, light_intensity: np.ndarray,
    trace_batch,                # callable(origins, dirs, t_max) -> (N,) 距离
    is_inside,                  # callable(P (N,2)) -> bool
    sample_albedo,              # callable(P (N,2)) -> (N, 3)
    ao_rays: int = 8,
    ao_radius: float = 0.25,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    xs = (np.arange(image_res) + 0.5) / image_res * world_size
    ys = (np.arange(image_res) + 0.5) / image_res * world_size
    PXY = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    N = len(PXY)

    inside_mask = is_inside(PXY)
    albedo_at_pixel = sample_albedo(PXY)

    # ----- 直接光: 像素 → 光源 -----
    to_light = light_pos[None, :] - PXY
    dist = np.linalg.norm(to_light, axis=1)
    dir_l = to_light / np.maximum(dist[:, None], 1e-8)
    t_max_direct = np.maximum(dist - 1e-3, 1e-3)
    t_hit = trace_batch(PXY, dir_l, t_max_direct)
    visible = (t_hit >= dist - 1e-3).astype(np.float64)
    falloff = 1.0 / (dist ** 2 + 0.02)
    direct = visible[:, None] * light_intensity[None, :] * falloff[:, None]

    # ----- AO + 一阶间接漫反射 -----
    indirect = np.zeros((N, 3), dtype=np.float64)
    if ao_rays > 0:
        angles = (np.arange(ao_rays) + rng.random()) * (2 * np.pi / ao_rays)
        ao_dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        for d in ao_dirs:
            d_b = np.broadcast_to(d, (N, 2))
            t_max_ao = np.full(N, ao_radius)
            t_ao = trace_batch(PXY, d_b, t_max_ao)
            hit = t_ao < ao_radius
            if not hit.any():
                continue
            hp = PXY + d_b * t_ao[:, None]
            hp = np.clip(hp, 1e-4, world_size - 1e-4)
            alb = sample_albedo(hp)
            weight = np.where(hit, (1.0 - t_ao / ao_radius), 0.0)
            indirect += alb * weight[:, None] / ao_rays
        indirect *= 0.6

    color = direct + indirect

    # 像素位于 occluder 内部 → 显示其 albedo (低亮度) 替换
    color[inside_mask] = albedo_at_pixel[inside_mask] * 0.15

    return np.clip(color.reshape(image_res, image_res, 3), 0.0, None)


def tonemap(img: np.ndarray) -> np.ndarray:
    """Reinhard-ish: 1 - exp(-x). 让 RMSE 跟视觉感知更接近"""
    return 1.0 - np.exp(-img)


# =====================================================================
# 把场景构造 / 训练 / 烘焙 / 渲染 / 出图 串起来
# =====================================================================

def build_scene() -> tuple[list[Primitive], np.ndarray, np.ndarray]:
    """返回 (occluder primitives, light_pos, light_intensity)"""
    scene = [
        Circle(center=[0.35, 0.50], radius=0.13, albedo=[0.95, 0.30, 0.20]),  # 红圆
        Rect(center=[0.70, 0.45], half=[0.10, 0.18],
             albedo=[0.20, 0.45, 0.95]),                                       # 蓝矩形
        Circle(center=[0.50, 0.20], radius=0.08, albedo=[0.25, 0.85, 0.30]),  # 绿小圆
    ]
    # 光源放右上, 让阴影投到 occluder 的左下方, 三幅图对比明显
    light_pos = np.array([0.85, 0.88], dtype=np.float64)
    light_intensity = np.array([1.0, 0.95, 0.85], dtype=np.float64) * 1.4
    return scene, light_pos, light_intensity


def main():
    parser = argparse.ArgumentParser(
        description="2D 原型: per-mesh MLP → bake voxel → voxel trace GI",
    )
    parser.add_argument("--image-res", type=int, default=96,
                        help="渲染输出图分辨率")
    parser.add_argument("--voxel-res", type=int, default=64,
                        help="world voxel grid 边长 (≥ image-res 时离散误差小)")
    parser.add_argument("--ao-rays", type=int, default=8,
                        help="每像素 AO/间接光采样数 (0 关闭)")
    parser.add_argument("--ao-radius", type=float, default=0.25,
                        help="AO 最大距离 (世界单位)")
    parser.add_argument("--hidden", type=int, default=16,
                        help="per-mesh MLP 隐藏层宽度")
    parser.add_argument("--layers", type=int, default=2,
                        help="per-mesh MLP 隐藏层数")
    parser.add_argument("--freqs", type=int, default=4,
                        help="Fourier 编码频段数 (0=直接喂坐标)")
    parser.add_argument("--mlp-steps", type=int, default=2000,
                        help="每个 mesh 的 MLP 训练步数")
    parser.add_argument("--mlp-samples", type=int, default=2000,
                        help="每个 mesh 的训练采样点数")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    world_size = 1.0

    # 1. 构造场景
    scene, light_pos, light_intensity = build_scene()
    print(f"Scene: {len(scene)} primitives, world_size={world_size}")

    # 2. 训练 per-mesh MLP
    mlps: list[dict] = []
    print(
        f"\n[Train] per-mesh MLP: hidden={args.hidden} layers={args.layers} "
        f"freqs={args.freqs} steps={args.mlp_steps} samples={args.mlp_samples}"
    )
    for k, prim in enumerate(scene):
        mlp = train_mesh_mlp(
            prim,
            hidden=args.hidden, layers=args.layers, freqs=args.freqs,
            steps=args.mlp_steps, n_samples=args.mlp_samples,
            seed=args.seed + k,
        )
        mlps.append(mlp)
        print(
            f"  {prim.name:>6s} #{k}: loss={mlp['loss']:.3e}  "
            f"params={mlp['n_params']}"
        )

    total_mlp = sum(m["n_params"] for m in mlps)
    voxel_floats_per_mesh = args.voxel_res * args.voxel_res * 4  # occ+rgb
    print(
        f"\n[Storage] per-mesh MLP 合计: {total_mlp} floats "
        f"({total_mlp * 4} B); "
        f"对应 dense voxel 单 mesh: ~{voxel_floats_per_mesh} floats"
    )

    # 3. Bake world voxel
    print(f"\n[Bake] world voxel grid: {args.voxel_res}×{args.voxel_res}")
    occ_gt, alb_gt = bake_voxel_from_gt(scene, args.voxel_res, world_size)
    occ_mlp, alb_mlp = bake_voxel_from_mlp(
        scene, mlps, args.voxel_res, world_size,
    )
    # bake 误差
    occ_diff = float(np.mean(np.abs(occ_mlp - occ_gt)))
    alb_diff = float(np.mean(np.abs(alb_mlp - alb_gt)))
    print(f"  bake L1 误差  occ={occ_diff:.4f}  albedo={alb_diff:.4f}")

    # 4. 三路渲染
    print(f"\n[Render] image_res={args.image_res}  ao_rays={args.ao_rays}")

    def is_inside_gt(P):
        return point_inside_any_world(scene, P)

    def sample_alb_gt(P):
        return sample_albedo_world(scene, P)

    def is_inside_voxel(P, occ_grid):
        W = occ_grid.shape[0]
        vs = world_size / W
        vi = np.clip((P[:, 0] / vs).astype(int), 0, W - 1)
        vj = np.clip((P[:, 1] / vs).astype(int), 0, W - 1)
        return occ_grid[vj, vi] > 0.5

    def sample_alb_voxel(P, occ_grid, alb_grid):
        W = occ_grid.shape[0]
        vs = world_size / W
        vi = np.clip((P[:, 0] / vs).astype(int), 0, W - 1)
        vj = np.clip((P[:, 1] / vs).astype(int), 0, W - 1)
        return alb_grid[vj, vi]

    # (a) GT 几何 trace
    img_gt = render(
        args.image_res, world_size, light_pos, light_intensity,
        trace_batch=lambda o, d, tm: gt_first_hit_batch(scene, o, d, tm),
        is_inside=is_inside_gt, sample_albedo=sample_alb_gt,
        ao_rays=args.ao_rays, ao_radius=args.ao_radius, seed=args.seed,
    )

    # (b) Voxel-GT trace
    img_vgt = render(
        args.image_res, world_size, light_pos, light_intensity,
        trace_batch=lambda o, d, tm: dda_first_hit_batch(
            o, d, tm, occ_gt, world_size,
        ),
        is_inside=lambda P: is_inside_voxel(P, occ_gt),
        sample_albedo=lambda P: sample_alb_voxel(P, occ_gt, alb_gt),
        ao_rays=args.ao_rays, ao_radius=args.ao_radius, seed=args.seed,
    )

    # (c) Voxel-MLP trace
    img_mlp = render(
        args.image_res, world_size, light_pos, light_intensity,
        trace_batch=lambda o, d, tm: dda_first_hit_batch(
            o, d, tm, occ_mlp, world_size,
        ),
        is_inside=lambda P: is_inside_voxel(P, occ_mlp),
        sample_albedo=lambda P: sample_alb_voxel(P, occ_mlp, alb_mlp),
        ao_rays=args.ao_rays, ao_radius=args.ao_radius, seed=args.seed,
    )

    # ----- 误差指标 (用 tonemap 后的图算, 避免被光源点拉爆) -----
    t_gt, t_vgt, t_mlp = tonemap(img_gt), tonemap(img_vgt), tonemap(img_mlp)
    rmse_vgt = float(np.sqrt(np.mean((t_vgt - t_gt) ** 2)))
    rmse_mlp = float(np.sqrt(np.mean((t_mlp - t_gt) ** 2)))
    rmse_mlp_vs_vgt = float(np.sqrt(np.mean((t_mlp - t_vgt) ** 2)))
    print(
        f"  tonemapped RMSE vs GT:  voxel-GT={rmse_vgt:.4f}  "
        f"voxel-MLP={rmse_mlp:.4f}\n"
        f"  RMSE MLP vs voxel-GT (隔离 MLP 压缩误差): {rmse_mlp_vs_vgt:.4f}"
    )

    # 5. 出图
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle(
        L(
            f"per-mesh MLP → voxel → GI  |  image={args.image_res}² "
            f"voxel={args.voxel_res}²  ao={args.ao_rays}  |  "
            f"MLP 合计 {total_mlp} floats  vs  dense voxel "
            f"~{voxel_floats_per_mesh*len(scene)} floats  "
            f"(压缩 {voxel_floats_per_mesh*len(scene)/max(total_mlp,1):.1f}×)  "
            f"|  tonemap RMSE: voxel-GT={rmse_vgt:.3f}  "
            f"voxel-MLP={rmse_mlp:.3f}",
            f"per-mesh MLP → voxel → GI  |  image={args.image_res}² "
            f"voxel={args.voxel_res}²",
        ),
        fontsize=10,
    )

    def show_image(ax, img, title):
        ax.imshow(np.clip(img, 0, 1), origin="lower", extent=[0, 1, 0, 1])
        ax.plot(light_pos[0], light_pos[1], marker="*",
                color="yellow", ms=14, mec="black", mew=0.8)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

    def show_grid(ax, grid, title, cmap="viridis", vmin=None, vmax=None):
        im = ax.imshow(grid, origin="lower", extent=[0, 1, 0, 1],
                       cmap=cmap, vmin=vmin, vmax=vmax)
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

    show_image(axes[0, 0], t_gt,
               L("GT (几何 trace)", "GT (geometric trace)"))
    show_image(axes[0, 1], t_vgt,
               L(f"Voxel-GT  RMSE={rmse_vgt:.4f}",
                 f"Voxel-GT  RMSE={rmse_vgt:.4f}"))
    show_image(axes[0, 2], t_mlp,
               L(f"Voxel-MLP  RMSE={rmse_mlp:.4f}",
                 f"Voxel-MLP  RMSE={rmse_mlp:.4f}"))
    diff = np.abs(t_mlp - t_gt).mean(axis=2)
    show_grid(axes[0, 3], diff,
              L(f"|Voxel-MLP − GT|  mean={diff.mean():.4f}",
                f"|Voxel-MLP − GT|  mean={diff.mean():.4f}"),
              cmap="hot", vmin=0, vmax=float(max(diff.max(), 1e-3)))

    # 第二行: voxel 内部数据可视化
    show_grid(axes[1, 0], occ_gt,
              L("Voxel occ (GT)", "Voxel occ (GT)"),
              cmap="gray", vmin=0, vmax=1)
    show_grid(axes[1, 1], occ_mlp,
              L("Voxel occ (MLP)", "Voxel occ (MLP)"),
              cmap="gray", vmin=0, vmax=1)
    axes[1, 2].imshow(np.clip(alb_gt, 0, 1), origin="lower",
                      extent=[0, 1, 0, 1])
    axes[1, 2].set_title(L("Voxel albedo (GT)", "Voxel albedo (GT)"),
                         fontsize=10)
    axes[1, 2].set_xticks([]); axes[1, 2].set_yticks([])
    axes[1, 3].imshow(np.clip(alb_mlp, 0, 1), origin="lower",
                      extent=[0, 1, 0, 1])
    axes[1, 3].set_title(L("Voxel albedo (MLP)", "Voxel albedo (MLP)"),
                         fontsize=10)
    axes[1, 3].set_xticks([]); axes[1, 3].set_yticks([])

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_dir = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(out_dir, "result_neural_mesh.png")
    fig.savefig(out, dpi=140)
    print(f"\n已保存: {out}")

    backend = matplotlib.get_backend().lower()
    if backend == "agg":
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
