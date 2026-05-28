"""
demo_neural_relighting.py

2D 顶视图 floor shading demo. 对比三种从 "light condition" 到 "地面亮度图"
的方案, 把光照效果直接画在地面上, 直观看到 shadow / penumbra / multi-light:

  1) GT             : 每像素 ray-cast 完整计算 (慢但精确)
  2) PRT-SH-Transfer: 经典 PRT (Sloan 2002).
                       每 probe 预烘 "visibility Fourier transfer" (与光照无关)
                       Runtime: light → SH (closed-form) → probe outgoing = ⟨T, L⟩
  3) Neural         : per-probe latent + 共享 MLP, MLP(latent, condition) → outgoing

物理:
  - 2D 顶视图. 地面 = [-1, 1]^2. 几个圆形柱子作 occluder.
  - L 个 directional light, 每个 (θ_i, I_i), 颜色固定 SUN_COLOR, 软影 cone SUN_ANG
  - 没有 BRDF cosine 项 (简化为 omni-diffuse 2D), outgoing(p) =
        ambient + ∫ V(p, ω) L(ω) dω / (2π)
    其中 L(ω) = Σ_i I_i · SUN_COLOR · cone(ω, θ_i)

用法:
    python demo_neural_relighting.py                          # L=3 默认
    python demo_neural_relighting.py --n-lights 4 --no-show
"""

from __future__ import annotations

import argparse
import os
import time
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

import demo                                  # noqa: F401  (后端 + CJK)
L = demo.L

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


# =====================================================================
# Scene
# =====================================================================

def build_scene(seed: int = 7, n_obs: int = 5) -> list[tuple[np.ndarray, float]]:
    rng = np.random.default_rng(seed)
    obs = []
    tries = 0
    while len(obs) < n_obs and tries < 200:
        c = rng.uniform(-0.62, 0.62, size=2)
        r = float(rng.uniform(0.12, 0.20))
        ok = all(np.linalg.norm(c - cc) > r + rr + 0.05
                 for cc, rr in obs)
        if ok:
            obs.append((c, r))
        tries += 1
    return obs


def inside_any(points: np.ndarray, obstacles) -> np.ndarray:
    flag = np.zeros(len(points), dtype=bool)
    for c, r in obstacles:
        flag |= np.linalg.norm(points - c[None], axis=1) < r + 0.005
    return flag


def ray_hit_any(origins: np.ndarray, dirs: np.ndarray,
                obstacles, t_max: float = 20.0) -> np.ndarray:
    """origins: (N, 2), dirs: (N, 2). 返回 (N,) bool."""
    if origins.ndim == 1:
        origins = np.broadcast_to(origins, dirs.shape).copy()
    N = dirs.shape[0]
    hit = np.zeros(N, dtype=bool)
    for c, r in obstacles:
        oc = origins - c[None]
        b = np.einsum("ij,ij->i", oc, dirs)
        c2 = np.einsum("ij,ij->i", oc, oc) - r * r
        disc = b * b - c2
        ok = disc > 0
        if not ok.any():
            continue
        sq = np.sqrt(np.clip(disc, 0, None))
        t_enter = -b - sq
        ok &= (t_enter > 1e-3) & (t_enter < t_max)
        hit |= ok
    return hit


# =====================================================================
# Light, Visibility, and Fourier basis
# 基函数: Y_0(ω) = 1, Y_{2k-1}(ω) = cos(kω), Y_{2k}(ω) = sin(kω)
# Plancherel (实数 Fourier):
#     ∫ f g dω = 2π·a_0·b_0 + π·Σ_k (a_kc b_kc + a_ks b_ks)
# 所以归一化的 "outgoing scalar" = (1/2π)∫ V·L dω
#     = V_0·L_0 + (1/2) Σ (V_kc L_kc + V_ks L_ks)
# =====================================================================

SUN_COLOR = np.array([1.00, 0.92, 0.65])
AMBIENT   = np.array([0.04, 0.05, 0.09])
SUN_ANG   = np.deg2rad(15.0)
GAIN      = 4.5                              # outgoing radiance 增益, 让 tonemap 后对比度更强


def fourier_inner_product_weights(K: int) -> np.ndarray:
    """W = diag(1, 0.5, 0.5, ..., 0.5) (per coefficient). outgoing = T·W·L."""
    w = np.full(2 * K + 1, 0.5)
    w[0] = 1.0
    return w


def project_signal(omega: np.ndarray, signal: np.ndarray, K: int) -> np.ndarray:
    """signal: (M,) 单 channel.  → (2K+1,) Fourier coefs.
    采用 sample-based 投影: a_0 = mean(f), a_kc = ⟨f, cos(kω)⟩·2/N, a_ks 同.
    (使得 reconstruct_signal 还原回去精度足够; 与 Plancherel 自洽.)
    """
    M = len(omega)
    out = [signal.mean()]                                # a_0
    for k in range(1, K + 1):
        c = (signal * np.cos(k * omega)).mean() * 2.0
        s = (signal * np.sin(k * omega)).mean() * 2.0
        out.extend([c, s])
    return np.array(out)


def reconstruct_signal(coefs: np.ndarray, omega: np.ndarray,
                       K: int) -> np.ndarray:
    out = np.full(len(omega), coefs[0], dtype=np.float64)
    for k in range(1, K + 1):
        out += coefs[2 * k - 1] * np.cos(k * omega)
        out += coefs[2 * k]     * np.sin(k * omega)
    return out


# 预计算: 单位 cone (在 θ=0, intensity=1) 的 Fourier coefs
# 对于其他 (θ, I), light SH = I · rotate(cone_SH, θ)
# rotation in Fourier basis:
#   旋转 ω → ω - θ 把 cos(kω) 变 cos(k(ω-θ)) = cos(kω) cos(kθ) + sin(kω) sin(kθ)
#   所以 [cos_k, sin_k] 系数对应  R(kθ) 旋转

def cone_template_sh(K: int, n_omega: int = 512) -> np.ndarray:
    """cone(ω, 0) Fourier 系数 (intensity=1, peak at ω=0)"""
    omega = np.linspace(0, 2 * np.pi, n_omega, endpoint=False)
    cos_w = np.cos(omega)
    cos_a = np.cos(SUN_ANG)
    t = np.clip((cos_w - cos_a) / (1.0 - cos_a + 1e-9), 0, 1)
    cone = t * t * (3.0 - 2.0 * t)
    return project_signal(omega, cone, K)


def rotated_cone_sh(template_sh: np.ndarray, theta: float, K: int) -> np.ndarray:
    """把 cone_template_sh 旋转 θ 角"""
    out = template_sh.copy()
    for k in range(1, K + 1):
        a = template_sh[2 * k - 1]
        b = template_sh[2 * k]
        ck, sk = np.cos(k * theta), np.sin(k * theta)
        out[2 * k - 1] =  a * ck + b * sk
        out[2 * k]     = -a * sk + b * ck
    return out


def light_sh_from_condition(lights: np.ndarray, cone_template: np.ndarray,
                            K: int) -> np.ndarray:
    """lights: (L, 2) [(θ, I)]. 返回 light SH (2K+1, 3).
    多光源 SH 线性叠加, 乘 SUN_COLOR per channel.
    """
    L_total = np.zeros(2 * K + 1)
    for theta, I in lights:
        L_total += I * rotated_cone_sh(cone_template, theta, K)
    return L_total[:, None] * SUN_COLOR[None, :]                 # (2K+1, 3)


# =====================================================================
# Probe field + bilinear lookup
# =====================================================================

def make_probe_grid_regular(n: int) -> tuple[np.ndarray, np.ndarray]:
    """regular n×n grid in [-1, 1]. 返回 (probes:(n², 2), axes:(n,))"""
    g = np.linspace(-0.97, 0.97, n)
    gx, gy = np.meshgrid(g, g, indexing="ij")
    P = np.stack([gx.ravel(), gy.ravel()], axis=1)
    return P, g


def bilinear_grid(values_2d: np.ndarray, axes: tuple[np.ndarray, np.ndarray],
                  query_pts: np.ndarray) -> np.ndarray:
    """values_2d: (Nx, Ny, *C), axes: (xa, ya), query_pts: (Q, 2)
    返回: (Q, *C) bilinear interp
    """
    xa, ya = axes
    qx = np.clip(query_pts[:, 0], xa[0], xa[-1])
    qy = np.clip(query_pts[:, 1], ya[0], ya[-1])
    iq = np.clip(np.searchsorted(xa, qx) - 1, 0, len(xa) - 2)
    jq = np.clip(np.searchsorted(ya, qy) - 1, 0, len(ya) - 2)
    wx = (qx - xa[iq]) / (xa[iq + 1] - xa[iq])
    wy = (qy - ya[jq]) / (ya[jq + 1] - ya[jq])
    while wx.ndim < values_2d.ndim - 1:
        wx = wx[..., None]
        wy = wy[..., None]
    v00 = values_2d[iq,     jq    ]
    v01 = values_2d[iq,     jq + 1]
    v10 = values_2d[iq + 1, jq    ]
    v11 = values_2d[iq + 1, jq + 1]
    return ((1 - wx) * (1 - wy) * v00 + (1 - wx) * wy * v01
            + wx * (1 - wy) * v10 + wx * wy * v11)


# =====================================================================
# Visibility SH @ each probe (per-probe transfer, with light-agnostic)
# =====================================================================

def compute_probe_visibility_sh(probes: np.ndarray, obstacles,
                                K: int, n_omega: int = 512) -> np.ndarray:
    """对每 probe 算 V(p, ω) 的 Fourier 系数 (grey, per probe).
    返回 (N_probe, 2K+1)
    """
    omega = np.linspace(0, 2 * np.pi, n_omega, endpoint=False)
    om_dirs = np.stack([np.cos(omega), np.sin(omega)], axis=1)
    out = np.zeros((len(probes), 2 * K + 1))
    for i, p in enumerate(probes):
        vis = (~ray_hit_any(p, om_dirs, obstacles)).astype(np.float64)
        out[i] = project_signal(omega, vis, K)
    return out


# =====================================================================
# Floor pixel rendering helpers
# =====================================================================

def make_floor(img_res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """floor_xy: (img_res, img_res, 2); 用于 visualization 时 (X, Y).
    返回 floor_xy + floor_mask (剔除 inside obstacle 的 pixel) 占位用.
    """
    g = np.linspace(-1.0, 1.0, img_res)
    gx, gy = np.meshgrid(g, g, indexing="xy")
    floor_xy = np.stack([gx, gy], axis=-1)
    return floor_xy, gx, gy


# ----- GT (per-pixel ray cast) -----

def gt_floor_shading(floor_xy: np.ndarray, lights: np.ndarray,
                     obstacles, n_omega: int = 128) -> np.ndarray:
    """floor_xy: (H, W, 2), lights: (L, 2).  → (H, W, 3) outgoing radiance.
    pipeline: 对每像素, 对 n_omega 个方向 ray-cast, 算 incoming radiance × visibility,
              然后用 (1/2π) ∫ V·L dω 作 outgoing (omni-diffuse 2D)
    """
    H, W, _ = floor_xy.shape
    omega = np.linspace(0, 2 * np.pi, n_omega, endpoint=False)
    om_dirs = np.stack([np.cos(omega), np.sin(omega)], axis=1)
    cos_a = np.cos(SUN_ANG)

    # 预算: per direction, 多光源 cone mask  (n_omega, L)
    n_light = lights.shape[0]
    sun_dirs = np.stack([np.cos(lights[:, 0]), np.sin(lights[:, 0])], axis=1)
    cos_to = om_dirs @ sun_dirs.T
    t = np.clip((cos_to - cos_a) / (1.0 - cos_a + 1e-9), 0, 1)
    cone_mask = t * t * (3.0 - 2.0 * t)                         # (n_omega, L)
    intens = lights[:, 1][None, :]                              # (1, L)
    L_per_dir = (cone_mask * intens).sum(axis=1)                # (n_omega,)

    flat_xy = floor_xy.reshape(-1, 2)
    M = flat_xy.shape[0]
    out = np.zeros((M, 3))

    # 大批量 ray cast: 一次 H*W*n_omega 条 ray
    # 内存: 200*200*128*2 floats ≈ 80 MB, OK
    # 但 ray_hit_any 内部 loop over obstacles → 总 cost ~ H*W*n_omega*n_obs
    # H=200, W=200, n_omega=128, n_obs=5 → 25.6M iterations
    # 用 batched 处理减少 Python overhead
    bs = 2048                                                   # pixel batch
    for s in range(0, M, bs):
        e = min(s + bs, M)
        b = e - s
        orig_b = np.repeat(flat_xy[s:e], n_omega, axis=0)
        dir_b = np.tile(om_dirs, (b, 1))
        vis_b = (~ray_hit_any(orig_b, dir_b, obstacles)).astype(np.float64)
        vis_b = vis_b.reshape(b, n_omega)
        # outgoing radiance = mean(V × L_per_dir) per channel
        mean_visible = (vis_b * L_per_dir[None, :]).mean(axis=1)
        out[s:e] = mean_visible[:, None] * SUN_COLOR[None] * GAIN + AMBIENT[None]
    return out.reshape(H, W, 3)


# ----- PRT-SH-Transfer (per-probe transfer + closed-form light SH) -----

class PRTSHTransfer:
    """经典 PRT (Sloan 2002).
    每 probe 存 transfer SH `t_p = V_SH(p)` (visibility 投到 Fourier, grey).
    Runtime:
      1. light SH `L = Σ_i I_i · rotated_cone_SH(θ_i)` (closed-form, per channel)
      2. probe outgoing scalar (per channel) = (t_p ⊙ W) · L_channel
      3. floor pixel = bilinear(probe outgoing) + ambient
    存储: N_probe × (2K+1) floats (grey transfer, 光照无关)
    """

    def __init__(self, probes: np.ndarray, probe_axes: np.ndarray,
                 obstacles, K: int):
        self.K = K
        self.probe_n = int(np.sqrt(len(probes)))
        self.axes = (probe_axes, probe_axes)
        print(f"  [PRT build] N_probe={len(probes)}, 计算 transfer SH ...")
        t0 = time.time()
        self.transfer = compute_probe_visibility_sh(probes, obstacles, K)
        # reshape 为 (probe_n, probe_n, 2K+1) 方便 bilinear
        self.transfer_grid = self.transfer.reshape(
            self.probe_n, self.probe_n, 2 * K + 1
        )
        self.cone_template = cone_template_sh(K)
        self.weights = fourier_inner_product_weights(K)
        print(f"  [PRT build] 用时 {time.time() - t0:.1f}s")

    def storage_floats(self) -> int:
        return int(self.transfer.size)

    def render_floor(self, lights: np.ndarray, floor_xy: np.ndarray) -> np.ndarray:
        H, W, _ = floor_xy.shape
        # 1) light SH  (2K+1, 3)
        L_sh = light_sh_from_condition(lights, self.cone_template, self.K)
        # 2) per probe outgoing (per channel) = transfer · (W ⊙ L_sh)
        weighted = self.weights[:, None] * L_sh                  # (2K+1, 3)
        probe_out = (self.transfer @ weighted) * GAIN            # (N_probe, 3)
        probe_out = probe_out.reshape(self.probe_n, self.probe_n, 3)
        # 3) bilinear → floor
        flat_xy = floor_xy.reshape(-1, 2)
        shaded = bilinear_grid(probe_out, self.axes, flat_xy)
        shaded = shaded.reshape(H, W, 3) + AMBIENT[None, None]
        return np.clip(shaded, 0, None)


# ----- Neural (per-probe latent + MLP, outputs outgoing per channel) -----

def encode_condition(cond: np.ndarray, theta_freqs: int) -> np.ndarray:
    """cond: (B, L, 2). 返回 (B, L*(2F+1))"""
    B = cond.shape[0]
    theta = cond[..., 0]
    I = cond[..., 1]
    if theta_freqs > 0:
        k = np.arange(1, theta_freqs + 1)
        kth = theta[..., None] * k[None, None, :]
        per_light = np.concatenate(
            [np.sin(kth), np.cos(kth), I[..., None]], axis=-1
        )
    else:
        per_light = np.stack(
            [np.cos(theta), np.sin(theta), I], axis=-1
        )
    return per_light.reshape(B, -1)


class NeuralRelight:
    """per-probe latent + 共享 MLP. condition → outgoing scalar (per channel).
    bilinear → floor."""

    def __init__(self, probe_n: int, n_lights: int,
                 latent_dim: int = 12, theta_freqs: int = 6,
                 hidden: int = 48, layers: int = 3, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.probe_n = probe_n
        self.n_probe = probe_n * probe_n
        self.L = n_lights
        self.latent_dim = latent_dim
        self.theta_freqs = theta_freqs
        self.latents = rng.normal(0, 0.1, size=(self.n_probe, latent_dim))
        per_light_dim = 2 * theta_freqs + 1 if theta_freqs > 0 else 3
        cond_dim = n_lights * per_light_dim
        in_dim = latent_dim + cond_dim
        out_dim = 3                                              # outgoing per channel
        self.in_dim = in_dim
        self.layers_ = demo._init_mlp(in_dim, hidden, out_dim, layers, rng)
        self.adam_state = demo._init_adam_state(self.layers_)
        self.lat_m = np.zeros_like(self.latents)
        self.lat_v = np.zeros_like(self.latents)
        self.axes = None                                         # 用 set_axes 注入

    def set_axes(self, probe_axes: np.ndarray):
        self.axes = (probe_axes, probe_axes)

    def storage_floats(self) -> int:
        return int(demo.count_mlp_params(self.layers_) + self.latents.size)

    def storage_breakdown(self) -> str:
        nm = demo.count_mlp_params(self.layers_)
        nl = int(self.latents.size)
        return f"MLP {nm} + latents {nl} = {nm + nl} floats"

    def _forward(self, probe_ids, cond):
        lat = self.latents[probe_ids]
        ce = encode_condition(cond, self.theta_freqs)
        X = np.concatenate([lat, ce], axis=1)
        out, zs, acts = demo._mlp_forward(self.layers_, X)
        return out, zs, acts

    def predict_probes(self, cond_single: np.ndarray) -> np.ndarray:
        """cond_single: (L, 2). 返回所有 probe 的 outgoing  (N_probe, 3)"""
        ids = np.arange(self.n_probe)
        cond = np.broadcast_to(cond_single, (self.n_probe, self.L, 2))
        out, _, _ = self._forward(ids, cond)
        return out

    def render_floor(self, lights: np.ndarray, floor_xy: np.ndarray
                     ) -> np.ndarray:
        H, W, _ = floor_xy.shape
        probe_out = self.predict_probes(lights).reshape(
            self.probe_n, self.probe_n, 3
        )
        flat_xy = floor_xy.reshape(-1, 2)
        shaded = bilinear_grid(probe_out, self.axes, flat_xy).reshape(H, W, 3)
        return np.clip(shaded + AMBIENT[None, None], 0, None)

    def train(self, gt_probe_table: np.ndarray, train_conds: np.ndarray,
              steps: int = 6000, batch: int = 2048, lr: float = 3e-3,
              log_every: int = 400):
        """gt_probe_table: (T, N_probe, 3)  — 每个 condition 下 probe outgoing GT.
        train_conds: (T, L, 2)
        """
        T = gt_probe_table.shape[0]
        rng = np.random.default_rng(123)
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for step in range(1, steps + 1):
            prog = (step - 1) / max(1, steps - 1)
            cur_lr = lr * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * prog)))
            ti = rng.integers(0, T, size=batch)
            pi = rng.integers(0, self.n_probe, size=batch)
            y = gt_probe_table[ti, pi]
            cond_batch = train_conds[ti]

            out, zs, acts = self._forward(pi, cond_batch)
            err = out - y
            loss = float(np.mean(err * err))
            d_out = 2.0 * err / batch
            grads = demo._mlp_backward(self.layers_, zs, acts, d_out)
            demo._mlp_apply_grads_adam(
                self.layers_, grads, self.adam_state, cur_lr, t=step,
            )
            # latent update
            d = d_out
            for li in range(len(self.layers_) - 1, -1, -1):
                if li > 0:
                    d_a = d @ self.layers_[li]["W"].T
                    d = d_a * demo._dleaky(zs[li - 1])
                else:
                    d_X = d @ self.layers_[0]["W"].T
                    break
            d_lat = d_X[:, :self.latent_dim]
            grad_l = np.zeros_like(self.latents)
            np.add.at(grad_l, pi, d_lat)
            self.lat_m = beta1 * self.lat_m + (1 - beta1) * grad_l
            self.lat_v = beta2 * self.lat_v + (1 - beta2) * (grad_l * grad_l)
            bc1 = 1 - beta1 ** step
            bc2 = 1 - beta2 ** step
            self.latents -= cur_lr * (
                (self.lat_m / bc1) / (np.sqrt(self.lat_v / bc2) + eps)
            )
            if step == 1 or step % log_every == 0 or step == steps:
                print(f"    step {step:5d}/{steps}  loss={loss:.5e}  "
                      f"lr={cur_lr:.4e}")


# =====================================================================
# GT @ probe (training target for Neural) — 与 PRT 同样的 closed-form pipeline
# 因为这里 visibility 是静态的, PRT 实际就是 GT (in SH-truncated form).
# 为了让 Neural 训练的目标和 PRT 一致,
# 我们直接用 PRT (visibility SH + closed-form light SH) 算 probe outgoing 作为 target.
# 注意: GT floor 仍然用完整 ray cast 算 (有 SH 截断误差以外的其他差异).
# =====================================================================

def gt_probe_outgoing(prt: PRTSHTransfer, lights: np.ndarray) -> np.ndarray:
    """直接调 PRT compute (SH-truncated GT at probes).  含 GAIN 与 PRT 一致."""
    L_sh = light_sh_from_condition(lights, prt.cone_template, prt.K)
    weighted = prt.weights[:, None] * L_sh
    return (prt.transfer @ weighted) * GAIN                      # (N_probe, 3)


# =====================================================================
# Plot helpers
# =====================================================================

def tonemap(img: np.ndarray) -> np.ndarray:
    return 1.0 - np.exp(-img * 1.6)


def draw_scene_overlay(ax, obstacles, lights):
    for c, r in obstacles:
        ax.add_patch(plt.Circle(c, r, color=(0.05, 0.05, 0.08),
                                ec="white", lw=0.4, zorder=5))
    for li, (theta, I) in enumerate(lights):
        sx, sy = 0.95 * np.cos(theta), 0.95 * np.sin(theta)
        size = 30 + 80 * I
        hues = [(1.0, 0.85, 0.30), (0.85, 0.55, 1.00),
                (0.55, 1.0, 0.75), (1.00, 0.55, 0.55)]
        col = hues[li % len(hues)]
        ax.plot([0, sx], [0, sy], color=col, lw=0.6, alpha=0.45, zorder=6)
        ax.scatter([sx], [sy], c=[col], s=size, marker="*", zorder=7,
                   edgecolors="k", linewidths=0.5)


def show_image(ax, img, title=None, vmin=None, vmax=None):
    ax.imshow(np.clip(tonemap(img), 0, 1), origin="lower",
              extent=[-1, 1, -1, 1], interpolation="bilinear")
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)


# =====================================================================
# Main
# =====================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-lights", type=int, default=3)
    ap.add_argument("--n-obs", type=int, default=5)
    ap.add_argument("--probe-n", type=int, default=10,
                    help="probe regular grid 边长 (实际 N²)")
    ap.add_argument("--sh-k", type=int, default=8,
                    help="Fourier SH 截断频段 K (PRT 用到)")
    ap.add_argument("--img-res", type=int, default=200,
                    help="地面图分辨率 (用于 GT/PRT/Neural 渲染对比)")
    ap.add_argument("--n-omega-gt", type=int, default=128,
                    help="GT 每像素的方向采样数")
    ap.add_argument("--n-train", type=int, default=512,
                    help="Neural 训练用 condition 数")
    ap.add_argument("--n-test", type=int, default=32,
                    help="评估用 unseen condition 数")
    ap.add_argument("--latent-dim", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--theta-freqs", type=int, default=8)
    ap.add_argument("--mlp-steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    # ----- Scene -----
    obstacles = build_scene(seed=args.seed, n_obs=args.n_obs)
    probes, probe_axes = make_probe_grid_regular(args.probe_n)
    N_probe = len(probes)
    print(f"[Scene] probe-grid={args.probe_n}²={N_probe}, "
          f"{len(obstacles)} obstacles, "
          f"L={args.n_lights}, K={args.sh_k}")

    # ----- PRT (classic SH-Transfer) -----
    print(f"\n[PRT-SH-Transfer] 离线烘 probe transfer SH ...")
    prt = PRTSHTransfer(probes, probe_axes, obstacles, args.sh_k)
    prt_kb = prt.storage_floats() * 4 / 1024

    # ----- Generate training & test conditions -----
    def sample_lights(n):
        thetas = rng.uniform(0, 2 * np.pi, size=(n, args.n_lights))
        intens = rng.uniform(0.25, 1.0, size=(n, args.n_lights))
        return np.stack([thetas, intens], axis=-1)               # (n, L, 2)

    train_conds = sample_lights(args.n_train)
    test_conds  = sample_lights(args.n_test)

    print(f"\n[GT @ probes] 为 Neural 训练准备 {args.n_train} 个 probe-target ...")
    gt_probe_train = np.stack([
        gt_probe_outgoing(prt, train_conds[i]) for i in range(args.n_train)
    ])                                                            # (T, N_p, 3)

    # ----- Neural train -----
    print(f"\n[Neural] latent={args.latent_dim} hidden={args.hidden} "
          f"layers={args.layers} θ-freqs={args.theta_freqs}")
    net = NeuralRelight(
        probe_n=args.probe_n, n_lights=args.n_lights,
        latent_dim=args.latent_dim, theta_freqs=args.theta_freqs,
        hidden=args.hidden, layers=args.layers, seed=args.seed,
    )
    net.set_axes(probe_axes)
    print(f"  parameters: {net.storage_breakdown()}")
    t0 = time.time()
    net.train(gt_probe_train, train_conds,
              steps=args.mlp_steps, batch=args.batch, lr=args.lr)
    print(f"  训练用时 {time.time() - t0:.1f}s")
    net_kb = net.storage_floats() * 4 / 1024

    # ----- Floor grid + 渲染 4 个 test 条件 -----
    floor_xy, gx, gy = make_floor(args.img_res)
    n_show = min(4, args.n_test)
    show_idx = np.linspace(0, args.n_test - 1, n_show).astype(int)

    print(f"\n[Render] {n_show} 个 test condition × 3 方案"
          f"  (img-res={args.img_res}²)")
    imgs_gt, imgs_prt, imgs_net = [], [], []
    t0 = time.time()
    for k, idx in enumerate(show_idx):
        lights = test_conds[idx]
        print(f"  cond {k+1}/{n_show} ...", end="", flush=True)
        t1 = time.time()
        img_gt = gt_floor_shading(floor_xy, lights, obstacles,
                                  n_omega=args.n_omega_gt)
        t2 = time.time()
        img_prt = prt.render_floor(lights, floor_xy)
        t3 = time.time()
        img_net = net.render_floor(lights, floor_xy)
        t4 = time.time()
        print(f"  GT={t2-t1:.1f}s  PRT={t3-t2:.2f}s  "
              f"Neural={t4-t3:.2f}s")
        imgs_gt.append(img_gt); imgs_prt.append(img_prt); imgs_net.append(img_net)
    print(f"  渲染总耗时 {time.time()-t0:.1f}s")

    # ----- RMSE on whole image space (tonemapped, on floor area = outside obstacle) -----
    flat_xy = floor_xy.reshape(-1, 2)
    floor_mask = ~inside_any(flat_xy, obstacles)
    floor_mask = floor_mask.reshape(args.img_res, args.img_res)

    def img_rmse(a, b):
        ta = tonemap(a); tb = tonemap(b)
        d = (ta - tb)[floor_mask]
        return float(np.sqrt(np.mean(d * d)))

    rmse_prt = np.mean([img_rmse(imgs_prt[k], imgs_gt[k]) for k in range(n_show)])
    rmse_net = np.mean([img_rmse(imgs_net[k], imgs_gt[k]) for k in range(n_show)])

    print(f"\n[Eval] floor-image RMSE (tonemapped, 仅地面区域):")
    print(f"  PRT-SH-Transfer: {rmse_prt:.4f}  (storage {prt_kb:.1f} KB)")
    print(f"  Neural         : {rmse_net:.4f}  (storage {net_kb:.1f} KB)")
    print(f"  存储比 PRT / Neural = {prt_kb / max(net_kb,1e-6):.3f}× "
          f"(Neural {'>' if net_kb > prt_kb else '<'} PRT)")

    # ----- Plot: 4 cond × 3 methods + difference rows -----
    print(f"\n[Plot] 出 figure ...")
    fig, axes = plt.subplots(3, n_show, figsize=(3.2 * n_show, 9.4))
    row_titles = [
        L("GT (per-pixel ray cast)", "GT (per-pixel ray cast)"),
        L(f"PRT-SH-Transfer  ({prt_kb:.1f} KB)", f"PRT  ({prt_kb:.1f} KB)"),
        L(f"Neural  ({net_kb:.1f} KB)", f"Neural  ({net_kb:.1f} KB)"),
    ]
    for c, idx in enumerate(show_idx):
        lights = test_conds[idx]
        # row 0: GT
        show_image(axes[0, c], imgs_gt[c],
                   title=f"cond #{idx}  L={args.n_lights}  "
                         f"I_avg={lights[:,1].mean():.2f}")
        draw_scene_overlay(axes[0, c], obstacles, lights)
        # row 1: PRT
        show_image(axes[1, c], imgs_prt[c])
        draw_scene_overlay(axes[1, c], obstacles, lights)
        # row 2: Neural
        show_image(axes[2, c], imgs_net[c])
        draw_scene_overlay(axes[2, c], obstacles, lights)
        if c == 0:
            for r in range(3):
                axes[r, c].set_ylabel(row_titles[r], fontsize=11)
            axes[1, c].text(
                -0.95, -0.93, f"RMSE = {rmse_prt:.3f}",
                fontsize=9, color="white",
                bbox=dict(facecolor="black", alpha=0.65, pad=2),
            )
            axes[2, c].text(
                -0.95, -0.93, f"RMSE = {rmse_net:.3f}",
                fontsize=9, color="white",
                bbox=dict(facecolor="black", alpha=0.65, pad=2),
            )

    fig.suptitle(L(
        f"Floor shading: GT vs Classic SH-PRT vs Neural  |  "
        f"{N_probe} probes, K={args.sh_k}, L={args.n_lights} lights  |  "
        f"PRT {prt_kb:.1f} KB   Neural {net_kb:.1f} KB   "
        f"RMSE_PRT={rmse_prt:.3f}  RMSE_Neural={rmse_net:.3f}",
        "Floor shading: GT vs PRT-SH vs Neural",
    ), fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_path = os.path.join(OUT_DIR, "result_neural_relighting.png")
    fig.savefig(out_path, dpi=140)
    print(f"  已保存: {out_path}")

    backend = matplotlib.get_backend().lower()
    if backend == "agg" or args.no_show:
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":
    main()
