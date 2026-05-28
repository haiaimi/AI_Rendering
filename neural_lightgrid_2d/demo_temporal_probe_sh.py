"""
Temporal Probe Compression - SH (Spherical Harmonics) 输出版
==============================================================

和 demo_temporal_probe.py 一样的 2D 场景, 但 probe 存储改成 2D-SH (Fourier basis)
系数, 对标工业界 PRT diffuse 方案 (七日世界 GDC 2024 路线).

关键改动:
    1. bake : 每 probe 每 θ 时刻 → SH=5 维系数 (l_max=2, Fourier basis: 1, cosφ, sinφ, cos2φ, sin2φ)
              通过对面光源 disk samples 投影获得方向性 incoming light
    2. MLP  : 输出维度 1 → 5, 输出层无激活 (支持负 SH 系数)
    3. norm : per-band normalization, 抑制 L0 主导 loss 的问题
    4. 渲染 : 像素双线性插值 SH 系数 → 用 fake normal 方向 evaluate SH 标量
    5. UI   : normal-field 模式切换 (uniform / centered / wave)
              让 SH 方向性效果可见

依赖与运行方式同 demo_temporal_probe.py.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Tuple

import numpy as np


# ---------------------------------------------------------------------------
# matplotlib backend / 字体 (同 demo_temporal_probe.py)
# ---------------------------------------------------------------------------
import importlib
import matplotlib

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _pick_interactive_backend() -> None:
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
from matplotlib.widgets import Slider, RadioButtons, CheckButtons  # noqa: E402
from matplotlib import patches as mpatches  # noqa: E402
from matplotlib import font_manager as _fm  # noqa: E402


def _setup_cjk_font() -> bool:
    win_fonts_dir = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    for p in [
        "/System/Library/Fonts/PingFang.ttc",
        os.path.join(win_fonts_dir, "msyh.ttc"),
        os.path.join(win_fonts_dir, "simhei.ttf"),
        os.path.join(win_fonts_dir, "simsun.ttc"),
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]:
        if os.path.exists(p):
            try:
                _fm.fontManager.addfont(p)
            except Exception:
                pass
    available = {f.name for f in _fm.fontManager.ttflist}
    for name in ("PingFang SC", "Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
        if name in available:
            plt.rcParams["font.sans-serif"] = [name] + plt.rcParams["font.sans-serif"]
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["axes.unicode_minus"] = False
            return True
    plt.rcParams["axes.unicode_minus"] = False
    return False


USE_CN = _setup_cjk_font()


def L(cn: str, en: str) -> str:
    return cn if USE_CN else en


# ---------------------------------------------------------------------------
# torch
# ---------------------------------------------------------------------------
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def resolve_device(name: str) -> torch.device:
    if name == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        print("[warn] CUDA 不可用, 回退到 CPU", flush=True)
        return torch.device("cpu")
    return torch.device(name)


# ---------------------------------------------------------------------------
# 场景
# ---------------------------------------------------------------------------


@dataclass
class Scene:
    """2D 场景, image 坐标系 (y 向下, [0,1]²)."""

    box_min: Tuple[float, float] = (0.30, 0.50)
    box_max: Tuple[float, float] = (0.70, 0.62)

    arc_cx: float = 0.50
    arc_cy: float = 0.18
    arc_R: float = 0.32
    light_intensity: float = 2.0
    light_falloff_scale: float = 0.45

    light_radius: float = 0.03
    light_samples: int = 24

    grid_n: int = 16
    n_baked: int = 12

    def light_pos(self, theta: torch.Tensor) -> torch.Tensor:
        x = self.arc_cx + self.arc_R * torch.cos(theta)
        y = self.arc_cy - self.arc_R * torch.sin(theta)
        return torch.stack([x, y], dim=-1)

    def probe_positions(self, device: torch.device) -> torch.Tensor:
        lin = torch.linspace(0.05, 0.95, self.grid_n, device=device)
        ys, xs = torch.meshgrid(lin, lin, indexing="ij")
        return torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)

    def baked_thetas(self, device: torch.device) -> torch.Tensor:
        return torch.linspace(0.0, math.pi, self.n_baked, device=device)


# ---------------------------------------------------------------------------
# Visibility / shading (GT 与原 demo 一致)
# ---------------------------------------------------------------------------


_DISK_CACHE: dict = {}


def get_disk_samples(n: int, device: torch.device,
                     dtype: torch.dtype = torch.float32) -> torch.Tensor:
    key = (int(n), str(device), str(dtype))
    if key in _DISK_CACHE:
        return _DISK_CACHE[key]
    if n <= 1:
        out = torch.zeros(1, 2, device=device, dtype=dtype)
    else:
        idx = torch.arange(n, device=device, dtype=dtype)
        t = (idx + 0.5) / n
        r = torch.sqrt(t)
        golden = math.pi * (3.0 - math.sqrt(5.0))
        a = idx * golden
        out = torch.stack([r * torch.cos(a), r * torch.sin(a)], dim=-1)
    _DISK_CACHE[key] = out
    return out


def segment_box_blocked(p0: torch.Tensor, p1: torch.Tensor,
                        bmin: torch.Tensor, bmax: torch.Tensor) -> torch.Tensor:
    d = p1 - p0
    eps = 1e-7
    inv_d = 1.0 / torch.where(torch.abs(d) < eps,
                              torch.full_like(d, eps), d)
    t_min = (bmin - p0) * inv_d
    t_max = (bmax - p0) * inv_d
    tnear = torch.minimum(t_min, t_max)
    tfar = torch.maximum(t_min, t_max)
    t_enter = tnear.max(dim=-1).values
    t_exit = tfar.min(dim=-1).values
    return (t_enter < t_exit) & (t_exit > 0.0) & (t_enter < 1.0)


def shade_scalar(p: torch.Tensor, light_pos: torch.Tensor,
                 scene: Scene, bmin_t: torch.Tensor, bmax_t: torch.Tensor,
                 light_disk: torch.Tensor | None = None) -> torch.Tensor:
    """每像素无方向 shading (与原 demo 一致, 用作 GT 标量参考)."""
    light_b = light_pos.expand_as(p)
    if light_disk is not None and scene.light_radius > 0 and light_disk.shape[0] > 1:
        S = light_disk.shape[0]
        p_exp = p.unsqueeze(-2).expand(*p.shape[:-1], S, 2)
        light_pts = light_b.unsqueeze(-2) + scene.light_radius * light_disk
        light_pts = light_pts.expand(*p.shape[:-1], S, 2)
        blocked = segment_box_blocked(p_exp, light_pts, bmin_t, bmax_t)
        diff = light_pts - p_exp
        d2 = (diff * diff).sum(dim=-1)
        falloff = 1.0 / (1.0 + d2 / (scene.light_falloff_scale ** 2))
        per = scene.light_intensity * falloff * (~blocked).float()
        return per.mean(dim=-1)
    else:
        blocked = segment_box_blocked(p, light_b, bmin_t, bmax_t)
        diff = light_b - p
        d2 = (diff * diff).sum(dim=-1)
        falloff = 1.0 / (1.0 + d2 / (scene.light_falloff_scale ** 2))
        return scene.light_intensity * falloff * (~blocked).float()


def render_gt_scalar(theta: torch.Tensor, H: int, W: int,
                     scene: Scene, bmin_t: torch.Tensor, bmax_t: torch.Tensor,
                     device: torch.device) -> torch.Tensor:
    """GT (scalar incoming light, 与 fake normal 无关)."""
    lin_x = torch.linspace(0.0, 1.0, W, device=device)
    lin_y = torch.linspace(0.0, 1.0, H, device=device)
    yy, xx = torch.meshgrid(lin_y, lin_x, indexing="ij")
    p = torch.stack([xx, yy], dim=-1)
    light_pos = scene.light_pos(theta)
    light_disk = (get_disk_samples(scene.light_samples, device)
                  if scene.light_radius > 0 else None)
    return shade_scalar(p, light_pos, scene, bmin_t, bmax_t, light_disk=light_disk)


def render_gt_directional(theta: torch.Tensor, H: int, W: int,
                          scene: Scene, bmin_t: torch.Tensor, bmax_t: torch.Tensor,
                          normal_phi: torch.Tensor,
                          device: torch.device) -> torch.Tensor:
    """GT with 方向性 shading: irradiance ≈ scalar * max(0, cos(φ_light - φ_n)).

    这是"PRT diffuse with point light"的解析形式, 让 GT 也带方向性,
    使得 SH 重建有意义对比.
    """
    scalar = render_gt_scalar(theta, H, W, scene, bmin_t, bmax_t, device)  # (H, W)
    lin_x = torch.linspace(0.0, 1.0, W, device=device)
    lin_y = torch.linspace(0.0, 1.0, H, device=device)
    yy, xx = torch.meshgrid(lin_y, lin_x, indexing="ij")
    light_pos = scene.light_pos(theta)
    dx = light_pos[0] - xx
    dy = light_pos[1] - yy
    phi_light = torch.atan2(dy, dx)
    # Lambert cos lobe (clamped)
    cos_term = torch.clamp(torch.cos(phi_light - normal_phi), min=0.0)
    return scalar * cos_term


# ---------------------------------------------------------------------------
# 2D Spherical Harmonics (Fourier basis)
# ---------------------------------------------------------------------------


def sh_dim(l_max: int) -> int:
    return 2 * l_max + 1


def sh_basis_2d(phi: torch.Tensor, l_max: int) -> torch.Tensor:
    """phi (...,) -> (..., 2*l_max+1) Fourier basis. Orthonormal on [0, 2π].

    Basis: 1/√(2π), (1/√π) cos(l φ), (1/√π) sin(l φ)  for l=1..l_max
    """
    norm0 = 1.0 / math.sqrt(2 * math.pi)
    norm_l = 1.0 / math.sqrt(math.pi)
    out = [torch.full_like(phi, norm0)]
    for l in range(1, l_max + 1):
        out.append(norm_l * torch.cos(l * phi))
        out.append(norm_l * torch.sin(l * phi))
    return torch.stack(out, dim=-1)


def sh_eval_2d(coefs: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """coefs (..., SH), phi (...,) → (...,)
    Broadcast: coefs 与 phi 前导维相同.
    """
    l_max_local = (coefs.shape[-1] - 1) // 2
    Y = sh_basis_2d(phi, l_max_local)  # (..., SH)
    return (coefs * Y).sum(dim=-1)


# ---------------------------------------------------------------------------
# UE5 风格 per-brick 归一化 (固定 SH-basis 物理常数 + per-brick L0 scale)
# ---------------------------------------------------------------------------


def make_sh_basis_norm_2d(l_max: int) -> torch.Tensor:
    """2D Fourier basis 的"UE 风格" 固定归一化系数 (与场景无关).

    UE 3D 版的物理思想:
        Y_00 = 1/(2√π) ≈ 0.282095
        Y_lm 最大值 = √(3/(4π)), √(15/(4π)), ...
        ratio = Y_00 / |Y_lm|_max  → 让 L_lm 经过 ratio 缩放后, "物理满量程" == L0

    2D Fourier basis:
        Y_0    = 1/√(2π) ≈ 0.39894   → |Y_0|_max = 0.39894
        Y_lm   = 1/√(π)  ≈ 0.56419   → |Y_lm|_max = 0.56419
        ratio  = Y_0_max / Y_lm_max = √(π) / √(2π) = 1/√2 ≈ 0.7071

    返回 (SH,) 缩放系数. L0 = 1.0 (不动), L1+ = 1/√2.
    """
    SH = 2 * l_max + 1
    out = torch.ones(SH)
    if l_max >= 1:
        out[1:] = 1.0 / math.sqrt(2.0)
    return out


def compute_brick_id(grid_n: int, brick_size: int,
                     device: torch.device) -> torch.Tensor:
    """probe (N,) → brick_id (N,). 行主序 grid_n × grid_n."""
    if grid_n % brick_size != 0:
        raise ValueError(f"grid_n={grid_n} 必须能被 brick_size={brick_size} 整除")
    grid_side = grid_n // brick_size
    rows = torch.arange(grid_n, device=device).repeat_interleave(grid_n)
    cols = torch.arange(grid_n, device=device).repeat(grid_n)
    return (rows // brick_size) * grid_side + (cols // brick_size)


def normalize_sh_ue_brick(baked_sh: torch.Tensor, grid_n: int, brick_size: int,
                          l_max: int, eps: float = 1e-4) -> dict:
    """UE 风格 per-brick 归一化.

    Step 1: 每 brick 算 L0_max = max over (probes_in_brick, T) of |L0|
            这是该 brick 的 HDR 亮度量级 (将单独存储)
    Step 2: L0_norm  = L0 / L0_brick_max               → 范围 ~[0, 1]
            L1+_norm = L_k / L0_brick_max × ratio_k    → 范围 ~[-1, 1]
            其中 ratio_k = 固定 SH basis 物理常数, 不依赖场景

    优势 vs global per-band normalization:
      - 亮度精度高 (per-brick scale, 适合 HDR + 量化)
      - 阴影 brick 不会被亮 brick 拉低相对精度
      - 归一化系数 (除 L0_brick_max 外) 完全 scene-independent

    Returns dict:
        target_norm:   (N, T, SH) 归一化后用于训练
        l0_brick_max:  (n_bricks,) HDR scale 因子, 单独存储
        sh_basis_norm: (SH,)       固定常数 (不存)
        brick_id:      (N,)        每 probe 的 brick 索引 (推导而来)
    """
    device = baked_sh.device
    N, T, SH = baked_sh.shape
    bs = brick_size
    grid_side = grid_n // bs
    n_bricks = grid_side ** 2

    brick_id = compute_brick_id(grid_n, bs, device)            # (N,)

    # Per-brick L0 max (|L0|, max over all probes in brick + all baked time)
    l0_per_probe_t = baked_sh[..., 0].abs()                    # (N, T)
    l0_brick_max = torch.zeros(n_bricks, device=device,
                                dtype=baked_sh.dtype)
    # 用 scatter_max 风格累积; 直接 loop n_bricks (n=16, 很少, 不耗时)
    for b in range(n_bricks):
        mask = (brick_id == b)
        if mask.any():
            l0_brick_max[b] = l0_per_probe_t[mask].max()
    l0_brick_max = l0_brick_max.clamp(min=eps)

    sh_basis_norm = make_sh_basis_norm_2d(l_max).to(device)    # (SH,)

    # 归一化: ratio (固定) × value (变) / brick_scale (per-brick)
    probe_scale = l0_brick_max[brick_id]                        # (N,)
    target_norm = (baked_sh
                   * sh_basis_norm.view(1, 1, -1)
                   / probe_scale.view(-1, 1, 1))                # (N, T, SH)

    return {
        "target_norm": target_norm,
        "l0_brick_max": l0_brick_max,
        "sh_basis_norm": sh_basis_norm,
        "brick_id": brick_id,
    }


def denormalize_sh_ue_brick(pred_norm: torch.Tensor,
                            brick_id: torch.Tensor,
                            l0_brick_max: torch.Tensor,
                            sh_basis_norm: torch.Tensor) -> torch.Tensor:
    """从 UE 风格归一化空间恢复 raw SH 系数.
    pred_norm shape (N, SH) 或 (N, T, SH).
    """
    probe_scale = l0_brick_max[brick_id]                       # (N,)
    if pred_norm.dim() == 2:
        return (pred_norm * probe_scale.view(-1, 1)
                / sh_basis_norm.view(1, -1))
    elif pred_norm.dim() == 3:
        return (pred_norm * probe_scale.view(-1, 1, 1)
                / sh_basis_norm.view(1, 1, -1))
    else:
        raise ValueError(f"pred_norm shape 不支持: {pred_norm.shape}")


# ---------------------------------------------------------------------------
# Bake probes → SH (Fourier) 系数
# ---------------------------------------------------------------------------


def bake_probes_sh(scene: Scene, device: torch.device,
                    l_max: int = 2) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """每 probe 每 θ 时刻 → SH 系数 (incoming light 方向分布).

    实现: 对面光源 disk 采样多个点, 每个采样点贡献一个 delta-direction 的
         visibility * intensity, 投影到 SH basis 后累加.

    return:
        probe_pos     (N, 2)
        baked_thetas  (T,)
        baked_sh      (N, T, SH)
    """
    SH = sh_dim(l_max)
    probe_pos = scene.probe_positions(device)
    baked_thetas = scene.baked_thetas(device)
    bmin_t = torch.tensor(scene.box_min, device=device, dtype=torch.float32)
    bmax_t = torch.tensor(scene.box_max, device=device, dtype=torch.float32)
    light_positions = scene.light_pos(baked_thetas)  # (T, 2)
    light_disk = (get_disk_samples(scene.light_samples, device)
                  if scene.light_radius > 0 else None)
    N = probe_pos.shape[0]
    T = baked_thetas.shape[0]

    if light_disk is None or scene.light_radius <= 0 or light_disk.shape[0] <= 1:
        # Point light
        p_b = probe_pos[:, None, :].expand(N, T, 2)
        l_b = light_positions[None, :, :].expand(N, T, 2)
        blocked = segment_box_blocked(p_b, l_b, bmin_t, bmax_t)
        diff = l_b - p_b
        d2 = (diff * diff).sum(dim=-1)
        falloff = 1.0 / (1.0 + d2 / (scene.light_falloff_scale ** 2))
        intensity = scene.light_intensity * falloff * (~blocked).float()  # (N, T)
        phi_light = torch.atan2(diff[..., 1], diff[..., 0])  # (N, T)
        Y_light = sh_basis_2d(phi_light, l_max)  # (N, T, SH)
        baked_sh = intensity.unsqueeze(-1) * Y_light
    else:
        # Area light: 对每个 disk sample 当作单个方向, 累加 SH 系数
        S = light_disk.shape[0]
        p_b = probe_pos[:, None, None, :].expand(N, T, S, 2)
        l_b = (light_positions[None, :, None, :]
               + scene.light_radius * light_disk.view(1, 1, S, 2))
        l_b = l_b.expand(N, T, S, 2)
        blocked = segment_box_blocked(p_b, l_b, bmin_t, bmax_t)
        diff = l_b - p_b
        d2 = (diff * diff).sum(dim=-1)
        falloff = 1.0 / (1.0 + d2 / (scene.light_falloff_scale ** 2))
        intensity_per = (scene.light_intensity * falloff * (~blocked).float()
                         / S)  # (N, T, S)
        phi_per = torch.atan2(diff[..., 1], diff[..., 0])
        Y_per = sh_basis_2d(phi_per, l_max)  # (N, T, S, SH)
        baked_sh = (intensity_per.unsqueeze(-1) * Y_per).sum(dim=2)  # (N, T, SH)

    return probe_pos, baked_thetas, baked_sh


# ---------------------------------------------------------------------------
# PRT 线性插值 (在 SH 系数上)
# ---------------------------------------------------------------------------


def prt_lookup_sh(baked_sh: torch.Tensor, baked_thetas: torch.Tensor,
                  theta: torch.Tensor) -> torch.Tensor:
    """baked_sh (N, T, SH), 在 baked_thetas 间线性插值 → (N, SH)."""
    T = baked_thetas.shape[0]
    if theta.dim() == 0:
        theta_v = float(theta)
    else:
        theta_v = float(theta)
    t_min = float(baked_thetas[0])
    t_max = float(baked_thetas[-1])
    if theta_v <= t_min:
        return baked_sh[:, 0, :]
    if theta_v >= t_max:
        return baked_sh[:, -1, :]
    pos = (theta_v - t_min) / (t_max - t_min) * (T - 1)
    i0 = int(math.floor(pos))
    i1 = min(i0 + 1, T - 1)
    w = pos - i0
    return baked_sh[:, i0, :] * (1.0 - w) + baked_sh[:, i1, :] * w


# ---------------------------------------------------------------------------
# Neural model: per-probe latent + 共享 MLP, 输出 SH 系数 (out_dim=SH)
# ---------------------------------------------------------------------------


class NeuralProbeSH(nn.Module):
    """共享 MLP, 输出 SH 系数. 输出层无激活 (支持负数 SH).

    probe_encoding: latent / coord / coord-fourier
    theta_encoding: linear / sincos / raw / fourier
    """
    def __init__(self, num_probes: int, sh_dim_out: int,
                 probe_pos: torch.Tensor | None = None,
                 latent_dim: int = 4,
                 probe_encoding: str = "latent",
                 probe_freq_bands: int = 6,
                 freq_bands: int = 2, hidden: int = 16,
                 theta_encoding: str = "sincos",
                 num_hidden_layers: int = 2):
        super().__init__()
        self.num_probes = num_probes
        self.sh_dim_out = sh_dim_out
        self.latent_dim = latent_dim
        self.probe_encoding = probe_encoding
        self.probe_freq_bands = probe_freq_bands
        self.freq_bands = freq_bands
        self.hidden = hidden
        self.theta_encoding = theta_encoding
        self.num_hidden_layers = num_hidden_layers

        if probe_encoding == "latent":
            self.latents = nn.Parameter(torch.randn(num_probes, latent_dim) * 0.1)
            self.probe_enc_dim = latent_dim
        elif probe_encoding == "coord":
            assert probe_pos is not None
            self.register_buffer("probe_pos_buf", probe_pos.detach().clone())
            self.probe_enc_dim = 2
        elif probe_encoding == "coord-fourier":
            assert probe_pos is not None
            self.register_buffer("probe_pos_buf", probe_pos.detach().clone())
            self.probe_enc_dim = 2 * 2 * probe_freq_bands
        else:
            raise ValueError(f"未知 probe_encoding: {probe_encoding}")

        if theta_encoding == "linear":
            self.theta_enc_dim = 1
        elif theta_encoding == "sincos":
            self.theta_enc_dim = 2
        elif theta_encoding == "raw":
            self.theta_enc_dim = 3
        elif theta_encoding == "fourier":
            self.theta_enc_dim = 2 * freq_bands
        else:
            raise ValueError(f"未知 theta_encoding: {theta_encoding}")
        in_dim = self.probe_enc_dim + self.theta_enc_dim

        if num_hidden_layers < 1:
            raise ValueError("num_hidden_layers 至少为 1")
        layers = [nn.Linear(in_dim, hidden), nn.SiLU()]
        for _ in range(num_hidden_layers - 1):
            layers.append(nn.Linear(hidden, hidden))
            layers.append(nn.SiLU())
        # 输出层无激活, 允许负 SH
        layers.append(nn.Linear(hidden, sh_dim_out))
        self.net = nn.Sequential(*layers)

    def get_probe_features(self) -> torch.Tensor:
        if self.probe_encoding == "latent":
            return self.latents
        elif self.probe_encoding == "coord":
            return self.probe_pos_buf
        else:
            freqs = (2.0 ** torch.arange(self.probe_freq_bands,
                                         device=self.probe_pos_buf.device,
                                         dtype=self.probe_pos_buf.dtype)) * math.pi
            x = self.probe_pos_buf.unsqueeze(-1) * freqs
            enc = torch.cat([torch.cos(x), torch.sin(x)], dim=-1)
            return enc.reshape(self.num_probes, -1)

    def encode_theta(self, theta: torch.Tensor) -> torch.Tensor:
        if self.theta_encoding == "linear":
            return theta.unsqueeze(-1) / math.pi
        elif self.theta_encoding == "sincos":
            return torch.cat([torch.sin(theta).unsqueeze(-1),
                              torch.cos(theta).unsqueeze(-1)], dim=-1)
        elif self.theta_encoding == "raw":
            t01 = theta.unsqueeze(-1) / math.pi
            return torch.cat([t01,
                              torch.sin(theta).unsqueeze(-1),
                              torch.cos(theta).unsqueeze(-1)], dim=-1)
        else:
            freqs = (2.0 ** torch.arange(self.freq_bands,
                                         device=theta.device,
                                         dtype=theta.dtype)) * math.pi
            x = theta.unsqueeze(-1) * freqs
            return torch.cat([torch.cos(x), torch.sin(x)], dim=-1)

    def forward(self, theta: torch.Tensor) -> torch.Tensor:
        """theta scalar -> (N, SH); theta (T,) -> (N, T, SH)"""
        probe_feat = self.get_probe_features()  # (N, D)
        if theta.dim() == 0:
            theta_enc = self.encode_theta(theta)
            x = torch.cat([probe_feat,
                           theta_enc.unsqueeze(0).expand(self.num_probes, -1)],
                          dim=-1)
            return self.net(x)  # (N, SH)
        else:
            T = theta.shape[0]
            theta_enc = self.encode_theta(theta)
            rep = probe_feat.unsqueeze(1).expand(-1, T, -1)
            enc = theta_enc.unsqueeze(0).expand(self.num_probes, -1, -1)
            x = torch.cat([rep, enc], dim=-1)
            return self.net(x)  # (N, T, SH)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Brick MLP, 输出 SH (batched bmm 实现)
# ---------------------------------------------------------------------------


class BrickNeuralProbeSH(nn.Module):
    """Per-brick MLP (batched, halo, 4 种 probe 特征), 输出 SH 系数."""
    def __init__(self, grid_n: int, sh_dim_out: int,
                 brick_size: int = 4, halo: int = 1,
                 latent_dim: int = 2, hidden: int = 4,
                 theta_encoding: str = "sincos", freq_bands: int = 2,
                 num_hidden_layers: int = 1,
                 probe_encoding: str = "latent",
                 probe_freq_bands: int = 4,
                 latent_share: bool = False):
        super().__init__()
        if grid_n % brick_size != 0:
            raise ValueError(f"grid_n={grid_n} 必须能被 brick_size={brick_size} 整除")
        if halo < 0:
            raise ValueError("halo 必须 >= 0")
        self.grid_n = grid_n
        self.sh_dim_out = sh_dim_out
        self.brick_size = brick_size
        self.halo = halo
        self.brick_size_halo = brick_size + 2 * halo
        self.halo_P = self.brick_size_halo ** 2
        self.central_P = brick_size ** 2
        self.num_probes = grid_n * grid_n
        self.n_bricks = (grid_n // brick_size) ** 2
        self.latent_dim = latent_dim
        self.hidden = hidden
        self.theta_encoding = theta_encoding
        self.freq_bands = freq_bands
        self.num_hidden_layers = num_hidden_layers
        self.probe_encoding = probe_encoding
        self.probe_freq_bands = probe_freq_bands
        self.latent_share = latent_share

        if theta_encoding == "linear":
            self.theta_enc_dim = 1
        elif theta_encoding == "sincos":
            self.theta_enc_dim = 2
        elif theta_encoding == "raw":
            self.theta_enc_dim = 3
        elif theta_encoding == "fourier":
            self.theta_enc_dim = 2 * freq_bands
        else:
            raise ValueError(f"未知 theta_encoding: {theta_encoding}")

        B = self.n_bricks
        H = hidden
        hP = self.halo_P

        if probe_encoding == "latent":
            if latent_share:
                self.latents_global = nn.Parameter(
                    torch.randn(self.num_probes, latent_dim) * 0.1)
            else:
                self.latents_b = nn.Parameter(
                    torch.randn(B, hP, latent_dim) * 0.1)
            self.probe_enc_dim = latent_dim
        elif probe_encoding == "coord":
            local_coords = self._build_local_coords(brick_size, halo)
            self.register_buffer("local_coords", local_coords)
            self.probe_enc_dim = 2
        elif probe_encoding == "coord-fourier":
            local_coords = self._build_local_coords(brick_size, halo)
            self.register_buffer("local_coords", local_coords)
            self.probe_enc_dim = 2 * 2 * probe_freq_bands
        else:
            raise ValueError(f"未知 probe_encoding: {probe_encoding}")

        in_dim = self.probe_enc_dim + self.theta_enc_dim

        def _stack_linears(in_d: int, out_d: int):
            Ws, bs = [], []
            for _ in range(B):
                lin = nn.Linear(in_d, out_d)
                Ws.append(lin.weight.detach().t().contiguous())
                bs.append(lin.bias.detach())
            W = nn.Parameter(torch.stack(Ws, dim=0))
            b = nn.Parameter(torch.stack(bs, dim=0).unsqueeze(1))
            return W, b

        self.W1, self.b1 = _stack_linears(in_dim, H)
        self.W_mid = nn.ParameterList()
        self.b_mid = nn.ParameterList()
        for _ in range(num_hidden_layers - 1):
            Wm, bm = _stack_linears(H, H)
            self.W_mid.append(Wm)
            self.b_mid.append(bm)
        self.W_out, self.b_out = _stack_linears(H, sh_dim_out)

        halo_idx = self._build_halo_indices(grid_n, brick_size, halo)
        self.register_buffer("halo_idx", halo_idx)

    @staticmethod
    def _build_halo_indices(grid_n: int, brick_size: int, halo: int) -> torch.Tensor:
        n_side = grid_n // brick_size
        all_idx = []
        for br in range(n_side):
            for bc in range(n_side):
                idx = []
                for r in range(br * brick_size - halo,
                               br * brick_size + brick_size + halo):
                    for c in range(bc * brick_size - halo,
                                   bc * brick_size + brick_size + halo):
                        rc = max(0, min(grid_n - 1, r))
                        cc = max(0, min(grid_n - 1, c))
                        idx.append(rc * grid_n + cc)
                all_idx.append(idx)
        return torch.tensor(all_idx, dtype=torch.long)

    @staticmethod
    def _build_local_coords(brick_size: int, halo: int) -> torch.Tensor:
        coords = []
        bs = brick_size
        for r in range(-halo, bs + halo):
            for c in range(-halo, bs + halo):
                cy = (r + 0.5) / bs
                cx = (c + 0.5) / bs
                coords.append([cx, cy])
        return torch.tensor(coords, dtype=torch.float32)

    def get_probe_features(self) -> torch.Tensor:
        B = self.n_bricks
        hP = self.halo_P
        if self.probe_encoding == "latent":
            if self.latent_share:
                return self.latents_global[self.halo_idx]
            else:
                return self.latents_b
        elif self.probe_encoding == "coord":
            return self.local_coords.unsqueeze(0).expand(B, -1, -1)
        else:
            coords = self.local_coords
            freqs = (2.0 ** torch.arange(self.probe_freq_bands,
                                          device=coords.device,
                                          dtype=coords.dtype)) * math.pi
            x_enc = coords.unsqueeze(-1) * freqs
            enc = torch.cat([torch.cos(x_enc), torch.sin(x_enc)], dim=-1)
            enc = enc.reshape(hP, -1)
            return enc.unsqueeze(0).expand(B, -1, -1)

    def encode_theta(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.dim() == 0:
            theta_v = theta.unsqueeze(0)
        else:
            theta_v = theta
        if self.theta_encoding == "linear":
            return theta_v.unsqueeze(-1) / math.pi
        elif self.theta_encoding == "sincos":
            return torch.cat([torch.sin(theta_v).unsqueeze(-1),
                              torch.cos(theta_v).unsqueeze(-1)], dim=-1)
        elif self.theta_encoding == "raw":
            t01 = theta_v.unsqueeze(-1) / math.pi
            return torch.cat([t01,
                              torch.sin(theta_v).unsqueeze(-1),
                              torch.cos(theta_v).unsqueeze(-1)], dim=-1)
        else:
            freqs = (2.0 ** torch.arange(self.freq_bands,
                                          device=theta.device,
                                          dtype=theta.dtype)) * math.pi
            x = theta_v.unsqueeze(-1) * freqs
            return torch.cat([torch.cos(x), torch.sin(x)], dim=-1)

    def forward(self, theta: torch.Tensor) -> torch.Tensor:
        """theta scalar -> (N, SH); theta (T,) -> (N, T, SH)"""
        scalar = (theta.dim() == 0)
        theta_enc = self.encode_theta(theta)              # (T, theta_enc_dim)
        T = theta_enc.shape[0]
        B = self.n_bricks
        hP = self.halo_P
        SH = self.sh_dim_out

        probe_feat = self.get_probe_features()             # (B, hP, probe_enc_dim)
        lat = probe_feat.unsqueeze(2).expand(B, hP, T, -1)
        enc = theta_enc.view(1, 1, T, -1).expand(B, hP, T, -1)
        x = torch.cat([lat, enc], dim=-1).reshape(B, hP * T, -1)

        x = torch.bmm(x, self.W1) + self.b1
        x = F.silu(x)
        for Wm, bm in zip(self.W_mid, self.b_mid):
            x = torch.bmm(x, Wm) + bm
            x = F.silu(x)
        x = torch.bmm(x, self.W_out) + self.b_out  # (B, hP*T, SH)
        x = x.reshape(B, hP, T, SH)

        # Scatter-add + average over overlapping (halo) probes
        x_flat = x.reshape(B * hP, T, SH)
        idx_flat = self.halo_idx.reshape(-1)  # (B*hP,)
        out = torch.zeros(self.num_probes, T, SH,
                          device=x_flat.device, dtype=x_flat.dtype)
        count = torch.zeros(self.num_probes,
                            device=x_flat.device, dtype=x_flat.dtype)
        # scatter_add 沿 dim=0 (probe id)
        out.scatter_add_(0,
                         idx_flat.view(-1, 1, 1).expand(-1, T, SH),
                         x_flat)
        count.scatter_add_(0, idx_flat,
                           torch.ones(B * hP, device=x_flat.device,
                                      dtype=x_flat.dtype))
        out = out / count.clamp(min=1.0).view(-1, 1, 1)

        if scalar:
            return out.squeeze(1)  # (N, SH)
        return out                  # (N, T, SH)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def per_brick_param_count(self) -> int:
        return self.param_count() // self.n_bricks

    def storage_breakdown(self) -> dict:
        mlp = sum(p.numel() for n, p in self.named_parameters()
                  if not n.startswith("latents"))
        latent = self.param_count() - mlp
        return {"latents": latent, "MLP": mlp, "total": self.param_count()}


# ---------------------------------------------------------------------------
# 训练: 多维输出 + per-band normalization + space-smooth
# ---------------------------------------------------------------------------


def train_neural_sh(model: nn.Module,
                    baked_sh: torch.Tensor,
                    baked_thetas: torch.Tensor,
                    steps: int = 4000,
                    lr: float = 5e-3,
                    verbose: bool = True,
                    smooth_w: float = 0.0,
                    weight_decay: float = 1e-4,
                    space_smooth_w: float = 0.0,
                    grid_n: int = None,
                    band_weights: torch.Tensor | None = None,
                    norm_mode: str = "global",
                    brick_size: int = 4,
                    l_max: int = 2) -> dict:
    """监督训练. baked_sh (N, T, SH), baked_thetas (T,).

    norm_mode:
      - "global"  : per-band 全局 mean/std (跨所有 probe 和 T), 简单, 默认
      - "ue-brick": UE5 风格 per-brick L0_max + 固定 SH basis ratio
                    L0 per-brick HDR scale 单独存, L1+ 在归一化后 ~[-1,1]
                    亮度精度更高 (per-brick scale), 量化友好
    """
    model.train()
    device = baked_sh.device

    if norm_mode == "global":
        sh_mean = baked_sh.mean(dim=(0, 1))                   # (SH,)
        sh_std = baked_sh.std(dim=(0, 1)).clamp(min=1e-5)
        target_norm = (baked_sh - sh_mean) / sh_std
        norm_stats = {"mode": "global",
                      "sh_mean": sh_mean,
                      "sh_std": sh_std}
        print(f"  [norm] mode=global  per-band mean/std (跨 {baked_sh.shape[0]} probe × "
              f"{baked_sh.shape[1]} θ)", flush=True)
        for k in range(baked_sh.shape[-1]):
            print(f"        band[{k}]  mean={sh_mean[k]:+.4f}  std={sh_std[k]:.4f}",
                  flush=True)
    elif norm_mode == "ue-brick":
        if grid_n is None:
            raise ValueError("ue-brick 模式需要传 grid_n")
        ne = normalize_sh_ue_brick(baked_sh, grid_n, brick_size, l_max)
        target_norm = ne["target_norm"]
        norm_stats = {"mode": "ue-brick",
                      "l0_brick_max": ne["l0_brick_max"],
                      "sh_basis_norm": ne["sh_basis_norm"],
                      "brick_id": ne["brick_id"]}
        l0m = ne["l0_brick_max"]
        print(f"  [norm] mode=ue-brick  per-brick L0 scale + 固定 SH-basis ratio  "
              f"n_bricks={l0m.shape[0]}  brick_size={brick_size}", flush=True)
        print(f"        L0_brick_max  range=[{l0m.min():.4f}, {l0m.max():.4f}]  "
              f"mean={l0m.mean():.4f}  (将单独存储, {l0m.numel()} floats)", flush=True)
        print(f"        sh_basis_norm = {ne['sh_basis_norm'].tolist()} "
              f"(固定常数, 不存)", flush=True)
        # 归一化后 target 的实际范围
        with torch.no_grad():
            for k in range(target_norm.shape[-1]):
                tn = target_norm[..., k]
                print(f"        target_norm[band {k}]  range=[{tn.min():+.3f}, "
                      f"{tn.max():+.3f}]  std={tn.std():.3f}", flush=True)
    else:
        raise ValueError(f"未知 norm_mode: {norm_mode}")

    if band_weights is None:
        band_w = torch.ones(baked_sh.shape[-1], device=device)
    else:
        band_w = band_weights.to(device)
    band_w = band_w / band_w.mean()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    log_every = max(steps // 10, 1)
    t_min = float(baked_thetas[0])
    t_max = float(baked_thetas[-1])
    t0 = time.time()

    for step in range(steps):
        pred = model(baked_thetas)  # (N, T, SH) 归一化空间预测
        sq_err = (pred - target_norm) ** 2
        loss_data = (sq_err * band_w.view(1, 1, -1)).mean()
        loss = loss_data

        if smooth_w > 0.0:
            n_sample = 32
            ts = torch.rand(n_sample, device=device) * (t_max - t_min) + t_min
            ts = ts.sort().values
            preds = model(ts)
            d2 = preds[:, 2:, :] - 2.0 * preds[:, 1:-1, :] + preds[:, :-2, :]
            loss_smooth = (d2 ** 2).mean()
            loss = loss + smooth_w * loss_smooth

        if space_smooth_w > 0.0 and grid_n is not None:
            P = pred.view(grid_n, grid_n, *pred.shape[1:])
            d2x = P[:, 2:] - 2.0 * P[:, 1:-1] + P[:, :-2]
            d2y = P[2:, :] - 2.0 * P[1:-1, :] + P[:-2, :]
            loss_space = (d2x ** 2).mean() + (d2y ** 2).mean()
            loss = loss + space_smooth_w * loss_space

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        if verbose and (step % log_every == 0 or step == steps - 1):
            with torch.no_grad():
                # 反归一化算 raw SH RMSE
                if norm_stats["mode"] == "global":
                    pred_denorm = pred * norm_stats["sh_std"] + norm_stats["sh_mean"]
                else:  # ue-brick
                    pred_denorm = denormalize_sh_ue_brick(
                        pred, norm_stats["brick_id"],
                        norm_stats["l0_brick_max"],
                        norm_stats["sh_basis_norm"])
                raw_rmse = torch.sqrt(((pred_denorm - baked_sh) ** 2).mean()).item()
            extras = [f"norm_loss={loss_data.item():.5f}"]
            if smooth_w > 0:
                extras.append(f"smooth_w={smooth_w}")
            if space_smooth_w > 0:
                extras.append(f"space_smooth_w={space_smooth_w}")
            extra = "  " + "  ".join(extras)
            print(f"  [neural] step {step:5d}/{steps}  raw_rmse(SH)={raw_rmse:.5f}  "
                  f"lr={sched.get_last_lr()[0]:.2e}{extra}", flush=True)

    if verbose:
        print(f"  [neural] 训练耗时 {time.time()-t0:.2f}s", flush=True)
    model.eval()

    return norm_stats


def model_predict_sh(model: nn.Module, theta: torch.Tensor,
                     norm_stats: dict) -> torch.Tensor:
    """从归一化空间还原 raw SH 系数."""
    pred_norm = model(theta)
    if norm_stats["mode"] == "global":
        return pred_norm * norm_stats["sh_std"] + norm_stats["sh_mean"]
    elif norm_stats["mode"] == "ue-brick":
        return denormalize_sh_ue_brick(
            pred_norm,
            norm_stats["brick_id"],
            norm_stats["l0_brick_max"],
            norm_stats["sh_basis_norm"])
    else:
        raise ValueError(f"未知 norm mode: {norm_stats['mode']}")


# ---------------------------------------------------------------------------
# Fake normal field (让 SH 方向性可见)
# ---------------------------------------------------------------------------


def make_normal_phi(H: int, W: int, device: torch.device,
                    mode: str = "centered") -> torch.Tensor:
    """生成像素 fake normal 方向 (radians). 返回 (H, W).

    mode:
      - 'uniform' : 全屏 (0, -1) → SH 退化为 DC term
      - 'centered': 朝向场景中心 (0.5, 0.5)
      - 'wave'    : 沿 x 周期性变化, 演示方向性
    """
    if mode == "uniform":
        return torch.full((H, W), -math.pi / 2, device=device)
    lin_x = torch.linspace(0.0, 1.0, W, device=device)
    lin_y = torch.linspace(0.0, 1.0, H, device=device)
    yy, xx = torch.meshgrid(lin_y, lin_x, indexing="ij")
    if mode == "centered":
        # 像素朝场景中心
        dx = 0.5 - xx
        dy = 0.5 - yy
        return torch.atan2(dy, dx)
    elif mode == "wave":
        # 沿 x 周期性扫描 normal 方向, 0..-2π
        return -2.0 * math.pi * xx + math.pi / 2
    else:
        return torch.full((H, W), -math.pi / 2, device=device)


# ---------------------------------------------------------------------------
# Probe SH grid -> 像素图像
# ---------------------------------------------------------------------------


def probe_sh_grid_to_image(probe_sh: torch.Tensor, grid_n: int,
                            H: int, W: int, normal_phi: torch.Tensor,
                            probe_xmin: float = 0.05, probe_xmax: float = 0.95,
                            probe_ymin: float = 0.05, probe_ymax: float = 0.95
                            ) -> torch.Tensor:
    """probe_sh (N, SH), normal_phi (H, W) → (H, W) 标量图.

    1) 双线性插值 SH 系数到每像素;  2) 在 normal_phi 方向 evaluate SH.
    """
    SH = probe_sh.shape[-1]
    g = probe_sh.t().reshape(1, SH, grid_n, grid_n)  # (1, SH, H, W) NCHW
    lin_x = torch.linspace(0.0, 1.0, W, device=probe_sh.device)
    lin_y = torch.linspace(0.0, 1.0, H, device=probe_sh.device)
    yy, xx = torch.meshgrid(lin_y, lin_x, indexing="ij")
    u = (xx - probe_xmin) / (probe_xmax - probe_xmin) * 2 - 1
    v = (yy - probe_ymin) / (probe_ymax - probe_ymin) * 2 - 1
    grid = torch.stack([u, v], dim=-1).unsqueeze(0)  # (1, H, W, 2)
    sh_at_px = F.grid_sample(g, grid, mode="bilinear",
                              padding_mode="border", align_corners=True)
    sh_at_px = sh_at_px.squeeze(0).permute(1, 2, 0)  # (H, W, SH)
    return sh_eval_2d(sh_at_px, normal_phi)


# ---------------------------------------------------------------------------
# 存储成本
# ---------------------------------------------------------------------------


def storage_floats_baked_sh(scene: Scene, sh_d: int) -> int:
    return scene.grid_n * scene.grid_n * scene.n_baked * sh_d


def storage_floats_neural(model: nn.Module) -> int:
    if hasattr(model, "param_count"):
        return model.param_count()
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# 可视化 overlay
# ---------------------------------------------------------------------------


def draw_overlay(ax, scene: Scene, light_xy: Tuple[float, float],
                 show_probe: bool = True,
                 probe_xy: np.ndarray | None = None,
                 brick_size: int = 0) -> None:
    bw = scene.box_max[0] - scene.box_min[0]
    bh = scene.box_max[1] - scene.box_min[1]
    ax.add_patch(mpatches.Rectangle(scene.box_min, bw, bh,
                                    linewidth=1.4, edgecolor="white",
                                    facecolor="none", alpha=0.85, zorder=5))
    ax.plot([light_xy[0]], [light_xy[1]], marker="*",
            markersize=14, markerfacecolor="#ffd24a",
            markeredgecolor="black", zorder=6)
    if scene.light_radius > 0:
        ax.add_patch(mpatches.Circle((light_xy[0], light_xy[1]),
                                     scene.light_radius,
                                     linewidth=0.8, edgecolor="#ffd24a",
                                     facecolor="none", alpha=0.7,
                                     linestyle="-", zorder=5))
    if show_probe and probe_xy is not None:
        ax.scatter(probe_xy[:, 0], probe_xy[:, 1], s=10,
                   c="#7af0ff", edgecolors="black",
                   linewidths=0.4, zorder=4, alpha=0.85)
    if brick_size > 0 and scene.grid_n % brick_size == 0:
        xmin, xmax = 0.05, 0.95
        ymin, ymax = 0.05, 0.95
        n_side = scene.grid_n // brick_size
        for i in range(1, n_side):
            t = i / n_side
            x = xmin + t * (xmax - xmin)
            y = ymin + t * (ymax - ymin)
            ax.axvline(x, color="#7af0ff", linewidth=0.6, alpha=0.35, zorder=3)
            ax.axhline(y, color="#7af0ff", linewidth=0.6, alpha=0.35, zorder=3)
    th_arc = np.linspace(0.0, math.pi, 64)
    ax_arc_x = scene.arc_cx + scene.arc_R * np.cos(th_arc)
    ax_arc_y = scene.arc_cy - scene.arc_R * np.sin(th_arc)
    ax.plot(ax_arc_x, ax_arc_y, color="#ffd24a", linewidth=1.0,
            linestyle="--", alpha=0.6, zorder=3)


def to_numpy_image(img: torch.Tensor) -> np.ndarray:
    return img.detach().cpu().numpy()


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--res", type=int, default=384)
    parser.add_argument("--grid-n", type=int, default=16)
    parser.add_argument("--baked", type=int, default=12)
    parser.add_argument("--light-radius", type=float, default=0.03)
    parser.add_argument("--light-samples", type=int, default=24)
    parser.add_argument("--sh-degree", type=int, default=2,
                        help="2D-SH 阶数 (1→3 系数, 2→5 系数, 3→7 系数)")
    parser.add_argument("--latent-dim", type=int, default=4)
    parser.add_argument("--probe-encoding",
                        choices=["latent", "coord", "coord-fourier"],
                        default="latent")
    parser.add_argument("--probe-freqs", type=int, default=6)
    parser.add_argument("--theta-encoding",
                        choices=["linear", "sincos", "raw", "fourier"],
                        default="sincos")
    parser.add_argument("--freqs", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=None,
                        help="MLP 隐藏宽 (global 默认 24, brick 默认 6)")
    parser.add_argument("--layers", type=int, default=None,
                        help="MLP 隐藏层数 (global 默认 2, brick 默认 1)")
    parser.add_argument("--brick-mode", action="store_true")
    parser.add_argument("--brick-size", type=int, default=4)
    parser.add_argument("--brick-halo", type=int, default=1)
    parser.add_argument("--brick-latent-share", action="store_true")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--smooth-w", type=float, default=0.0)
    parser.add_argument("--space-smooth-w", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--norm-mode",
                        choices=["global", "ue-brick"],
                        default="ue-brick",
                        help="SH 归一化方式: "
                             "global=per-band 全局 mean/std (简单), "
                             "ue-brick=UE5 风格 per-brick L0 + 固定 SH-basis ratio (推荐, "
                             "亮度精度高, 量化友好)")
    parser.add_argument("--norm-brick-size", type=int, default=4,
                        help="ue-brick 归一化的 brick 边长 (可与 --brick-size 不同)")
    parser.add_argument("--normal-mode",
                        choices=["uniform", "centered", "wave"],
                        default="centered",
                        help="渲染时 fake normal field: "
                             "uniform=朝上(SH 退化), centered=朝场景中心, wave=周期变化")
    parser.add_argument("--show-probes", action="store_true")
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.hidden is None:
        args.hidden = 6 if args.brick_mode else 24
    if args.layers is None:
        args.layers = 1 if args.brick_mode else 2

    device = resolve_device(args.device)
    print(f"[device] {device}", flush=True)

    scene = Scene(grid_n=args.grid_n, n_baked=args.baked,
                  light_radius=args.light_radius,
                  light_samples=args.light_samples)
    bmin_t = torch.tensor(scene.box_min, device=device, dtype=torch.float32)
    bmax_t = torch.tensor(scene.box_max, device=device, dtype=torch.float32)
    SH = sh_dim(args.sh_degree)

    # ---- 烘焙 SH ----
    t0 = time.time()
    probe_pos, baked_thetas, baked_sh = bake_probes_sh(scene, device, l_max=args.sh_degree)
    print(f"[bake] {scene.grid_n}x{scene.grid_n} probe × {scene.n_baked} θ × "
          f"SH={SH} (l_max={args.sh_degree})  在 {time.time()-t0:.2f}s 内完成", flush=True)
    print(f"[bake] SH 系数统计 (跨 probe & time):", flush=True)
    sh_mean = baked_sh.mean(dim=(0, 1))
    sh_std = baked_sh.std(dim=(0, 1))
    sh_amp = baked_sh.abs().max(dim=0).values.max(dim=0).values
    for k in range(SH):
        if k == 0:
            tag = "L0  (DC)"
        elif k % 2 == 1:
            l = (k + 1) // 2
            tag = f"L{l}c(cos {l}φ)"
        else:
            l = k // 2
            tag = f"L{l}s(sin {l}φ)"
        print(f"          {tag:12s}  mean={sh_mean[k]:+8.4f}  "
              f"std={sh_std[k]:.4f}  max|·|={sh_amp[k]:.4f}", flush=True)

    # ---- 训练 Neural ----
    if args.brick_mode:
        model = BrickNeuralProbeSH(
            grid_n=scene.grid_n, sh_dim_out=SH,
            brick_size=args.brick_size, halo=args.brick_halo,
            latent_dim=args.latent_dim, hidden=args.hidden,
            theta_encoding=args.theta_encoding, freq_bands=args.freqs,
            num_hidden_layers=args.layers,
            probe_encoding=args.probe_encoding,
            probe_freq_bands=args.probe_freqs,
            latent_share=args.brick_latent_share,
        ).to(device)
        bd = model.storage_breakdown()
        if args.probe_encoding == "latent":
            mode_tag = "latent-shared" if args.brick_latent_share else "latent-indep"
        else:
            mode_tag = args.probe_encoding
        print(f"[neural/brick] {model.n_bricks} bricks × {model.central_P} central "
              f"(+{model.halo_P - model.central_P} halo) probes/brick  "
              f"params={bd['total']} floats (latents {bd['latents']}, MLP {bd['MLP']})  "
              f"per-brick {model.per_brick_param_count()}  hidden={args.hidden}  "
              f"layers={args.layers}  halo={args.brick_halo}  "
              f"probe_enc={mode_tag}  out_dim=SH({SH})", flush=True)
    else:
        model = NeuralProbeSH(
            num_probes=probe_pos.shape[0], sh_dim_out=SH,
            probe_pos=probe_pos,
            latent_dim=args.latent_dim,
            probe_encoding=args.probe_encoding,
            probe_freq_bands=args.probe_freqs,
            freq_bands=args.freqs,
            hidden=args.hidden,
            theta_encoding=args.theta_encoding,
            num_hidden_layers=args.layers,
        ).to(device)
        lat = model.latents.numel() if hasattr(model, "latents") else 0
        mlp = model.param_count() - lat
        print(f"[neural] params={model.param_count()} floats (latents {lat}, MLP {mlp})  "
              f"probe_enc={args.probe_encoding}  theta_enc={args.theta_encoding}  "
              f"hidden={args.hidden}  layers={args.layers}  "
              f"out_dim=SH({SH})", flush=True)

    norm_stats = train_neural_sh(
        model, baked_sh, baked_thetas,
        steps=args.steps, lr=5e-3,
        smooth_w=args.smooth_w, weight_decay=args.weight_decay,
        space_smooth_w=args.space_smooth_w, grid_n=scene.grid_n,
        norm_mode=args.norm_mode, brick_size=args.norm_brick_size,
        l_max=args.sh_degree,
    )

    # ---- 评估: off-baked 角度上 SH 系数 RMSE ----
    with torch.no_grad():
        mid_thetas = (baked_thetas[:-1] + baked_thetas[1:]) * 0.5  # (M,)
        # GT SH at mid thetas
        scene_mid = Scene(grid_n=scene.grid_n,
                          n_baked=mid_thetas.shape[0],
                          light_radius=scene.light_radius,
                          light_samples=scene.light_samples)
        # 用同样的 bake 流程, 不同 thetas
        # 直接复用 bake 主体, 通过 hack thetas:
        bmin = bmin_t
        bmax = bmax_t
        Nprobe = probe_pos.shape[0]
        M = mid_thetas.shape[0]
        light_mid = scene.light_pos(mid_thetas)
        light_disk = (get_disk_samples(scene.light_samples, device)
                      if scene.light_radius > 0 else None)
        if light_disk is None:
            p_b = probe_pos[:, None, :].expand(Nprobe, M, 2)
            l_b = light_mid[None, :, :].expand(Nprobe, M, 2)
            blocked = segment_box_blocked(p_b, l_b, bmin, bmax)
            diff = l_b - p_b
            d2 = (diff * diff).sum(dim=-1)
            falloff = 1.0 / (1.0 + d2 / (scene.light_falloff_scale ** 2))
            intensity = scene.light_intensity * falloff * (~blocked).float()
            phi_l = torch.atan2(diff[..., 1], diff[..., 0])
            gt_sh_mid = intensity.unsqueeze(-1) * sh_basis_2d(phi_l, args.sh_degree)
        else:
            S = light_disk.shape[0]
            p_b = probe_pos[:, None, None, :].expand(Nprobe, M, S, 2)
            l_b = (light_mid[None, :, None, :]
                   + scene.light_radius * light_disk.view(1, 1, S, 2)).expand(Nprobe, M, S, 2)
            blocked = segment_box_blocked(p_b, l_b, bmin, bmax)
            diff = l_b - p_b
            d2 = (diff * diff).sum(dim=-1)
            falloff = 1.0 / (1.0 + d2 / (scene.light_falloff_scale ** 2))
            intensity_per = (scene.light_intensity * falloff * (~blocked).float()) / S
            phi_per = torch.atan2(diff[..., 1], diff[..., 0])
            gt_sh_mid = (intensity_per.unsqueeze(-1)
                          * sh_basis_2d(phi_per, args.sh_degree)).sum(dim=2)

        prt_mid = torch.stack(
            [prt_lookup_sh(baked_sh, baked_thetas, t) for t in mid_thetas], dim=1)  # (N, M, SH)
        neural_mid = model_predict_sh(model, mid_thetas, norm_stats)  # (N, M, SH)
        prt_rmse_mid = torch.sqrt(((prt_mid - gt_sh_mid) ** 2).mean()).item()
        neural_rmse_mid = torch.sqrt(((neural_mid - gt_sh_mid) ** 2).mean()).item()
    print(f"[eval] 在 baked 中点 (off-baked) θ 上的 SH-RMSE: "
          f"PRT={prt_rmse_mid:.5f}  Neural={neural_rmse_mid:.5f}", flush=True)

    # ---- 存储成本 ----
    baked_floats = storage_floats_baked_sh(scene, SH)
    neural_floats = storage_floats_neural(model)
    # ue-brick 模式还要存 per-brick L0 HDR scale (推理时反归一化必需)
    norm_extra = 0
    if norm_stats["mode"] == "ue-brick":
        norm_extra = norm_stats["l0_brick_max"].numel()  # n_bricks 个 float
    elif norm_stats["mode"] == "global":
        # 全局 mean + std: 2 × SH 个 float, 可忽略
        norm_extra = norm_stats["sh_mean"].numel() + norm_stats["sh_std"].numel()
    neural_total = neural_floats + norm_extra

    print(f"[storage] baked-PRT(SH) = {baked_floats} floats ({baked_floats*4} B)", flush=True)
    print(f"[storage] neural        = {neural_floats} floats (MLP+latent) + "
          f"{norm_extra} floats (norm) = {neural_total} floats ({neural_total*4} B)",
          flush=True)
    if neural_total < baked_floats:
        print(f"[storage] neural / baked = {neural_total/baked_floats:.2f}  "
              f"(压缩 {baked_floats/neural_total:.2f}x)", flush=True)
    else:
        print(f"[storage] neural 比 baked 多 {neural_total - baked_floats} floats", flush=True)

    # ---- UI ----
    H = W = int(args.res)
    state = {"theta": math.pi / 2.0,
             "show_probes": bool(args.show_probes),
             "normal_mode": args.normal_mode}

    probe_pos_np = to_numpy_image(probe_pos)

    fig = plt.figure(figsize=(15, 5.8))
    ax_gt = fig.add_subplot(1, 4, 1)
    ax_prt = fig.add_subplot(1, 4, 2)
    ax_nn = fig.add_subplot(1, 4, 3)
    ax_err = fig.add_subplot(1, 4, 4)
    for ax in (ax_gt, ax_prt, ax_nn, ax_err):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(0, 1)
        ax.set_ylim(1, 0)
        ax.set_aspect("equal")
    ax_gt.set_title(L("GT (per-pixel + fake normal)", "GT (per-pixel + fake normal)"))
    ax_prt.set_title(L(f"PRT-SH ({scene.n_baked} baked + 线性插值)",
                       f"PRT-SH ({scene.n_baked} baked + linear)"))
    ax_nn.set_title(L("Neural SH (MLP query)", "Neural SH (MLP query)"))
    ax_err.set_title(L("|Neural - GT|", "|Neural - GT|"))

    plt.subplots_adjust(left=0.04, right=0.99, bottom=0.24, top=0.85,
                        wspace=0.08)

    def render_all(theta_val: float):
        theta_t = torch.tensor(theta_val, device=device, dtype=torch.float32)
        normal_phi = make_normal_phi(H, W, device, state["normal_mode"])
        with torch.no_grad():
            gt_img = render_gt_directional(theta_t, H, W, scene, bmin_t, bmax_t,
                                            normal_phi, device)
            prt_sh = prt_lookup_sh(baked_sh, baked_thetas, theta_t)        # (N, SH)
            prt_img = probe_sh_grid_to_image(prt_sh, scene.grid_n, H, W, normal_phi)
            nn_sh = model_predict_sh(model, theta_t, norm_stats)            # (N, SH)
            nn_img = probe_sh_grid_to_image(nn_sh, scene.grid_n, H, W, normal_phi)
        return gt_img, prt_img, nn_img

    gt_img, prt_img, nn_img = render_all(state["theta"])
    err_img = (nn_img - gt_img).abs()

    vmax = float(max(gt_img.max(), prt_img.max(), nn_img.max())) * 1.0 + 1e-6
    vmin = float(min(gt_img.min(), prt_img.min(), nn_img.min())) * 1.0
    vmin = min(vmin, 0.0)
    vmax_err = float(max(err_img.max().item(), 0.1)) * 0.6 + 1e-6

    im_gt = ax_gt.imshow(to_numpy_image(gt_img), extent=(0, 1, 1, 0),
                          cmap="inferno", vmin=vmin, vmax=vmax)
    im_prt = ax_prt.imshow(to_numpy_image(prt_img), extent=(0, 1, 1, 0),
                           cmap="inferno", vmin=vmin, vmax=vmax)
    im_nn = ax_nn.imshow(to_numpy_image(nn_img), extent=(0, 1, 1, 0),
                          cmap="inferno", vmin=vmin, vmax=vmax)
    im_err = ax_err.imshow(to_numpy_image(err_img), extent=(0, 1, 1, 0),
                            cmap="magma", vmin=0.0, vmax=vmax_err)

    light_xy = scene.light_pos(torch.tensor(state["theta"])).numpy()
    overlays_drawn = {}

    def redraw_overlay(ax, key, light_xy_arr):
        for art in overlays_drawn.get(key, []):
            try:
                art.remove()
            except Exception:
                pass
        before = list(ax.patches) + list(ax.lines) + list(ax.collections)
        show_p = state["show_probes"] and (key != "gt")
        brick_sz = args.brick_size if (args.brick_mode and show_p) else 0
        draw_overlay(ax, scene, (light_xy_arr[0], light_xy_arr[1]),
                     show_probe=show_p, probe_xy=probe_pos_np,
                     brick_size=brick_sz)
        after = list(ax.patches) + list(ax.lines) + list(ax.collections)
        overlays_drawn[key] = [a for a in after if a not in before]

    def redraw_all_overlays(light_xy_arr):
        redraw_overlay(ax_gt, "gt", light_xy_arr)
        redraw_overlay(ax_prt, "prt", light_xy_arr)
        redraw_overlay(ax_nn, "nn", light_xy_arr)
        redraw_overlay(ax_err, "err", light_xy_arr)

    redraw_all_overlays(light_xy)

    info_text = fig.text(0.5, 0.93, "",
                         ha="center", va="center", fontsize=11)

    def update_info(theta_val: float, gt_img, prt_img, nn_img):
        prt_rmse = torch.sqrt(((prt_img - gt_img) ** 2).mean()).item()
        nn_rmse = torch.sqrt(((nn_img - gt_img) ** 2).mean()).item()
        info_text.set_text(
            L(f"θ={math.degrees(theta_val):5.1f}°  |  normal={state['normal_mode']}  |  "
              f"图像 RMSE  PRT={prt_rmse:.4f}  Neural={nn_rmse:.4f}  |  "
              f"存储  PRT={baked_floats}f  Neural={neural_total}f "
              f"(压缩 {baked_floats/max(neural_total,1):.2f}×, "
              f"SH={SH}/probe, norm={norm_stats['mode']})",
              f"θ={math.degrees(theta_val):5.1f}°  |  normal={state['normal_mode']}  |  "
              f"RMSE PRT={prt_rmse:.4f} Neural={nn_rmse:.4f}  |  "
              f"storage PRT={baked_floats}f Neural={neural_total}f "
              f"(x{baked_floats/max(neural_total,1):.2f}, SH={SH}, norm={norm_stats['mode']})"))

    update_info(state["theta"], gt_img, prt_img, nn_img)

    # Slider (θ)
    ax_slider = plt.axes([0.18, 0.10, 0.55, 0.04])
    slider = Slider(ax_slider, L("光源 θ (deg)", "Light θ (deg)"),
                    0.0, 180.0, valinit=math.degrees(state["theta"]))

    last_update_time = [0.0]

    def refresh():
        gt_img2, prt_img2, nn_img2 = render_all(state["theta"])
        err_img2 = (nn_img2 - gt_img2).abs()
        im_gt.set_data(to_numpy_image(gt_img2))
        im_prt.set_data(to_numpy_image(prt_img2))
        im_nn.set_data(to_numpy_image(nn_img2))
        im_err.set_data(to_numpy_image(err_img2))
        lp = scene.light_pos(torch.tensor(state["theta"])).numpy()
        redraw_all_overlays(lp)
        update_info(state["theta"], gt_img2, prt_img2, nn_img2)
        fig.canvas.draw_idle()

    def on_slider(val):
        now = time.time()
        if now - last_update_time[0] < 0.015:
            return
        last_update_time[0] = now
        state["theta"] = math.radians(slider.val)
        refresh()

    slider.on_changed(on_slider)

    # Normal mode radio
    ax_radio = plt.axes([0.04, 0.02, 0.13, 0.10])
    radio = RadioButtons(ax_radio,
                         (L("uniform", "uniform"),
                          L("centered", "centered"),
                          L("wave", "wave")),
                         active={"uniform": 0, "centered": 1, "wave": 2}[state["normal_mode"]])

    def on_radio(_label):
        # 选项严格匹配字符串 (中英文相同)
        v = radio.value_selected
        for tag in ("uniform", "centered", "wave"):
            if v == tag:
                state["normal_mode"] = tag
                break
        refresh()

    radio.on_clicked(on_radio)

    # Probe check
    ax_check = plt.axes([0.86, 0.02, 0.12, 0.07])
    check = CheckButtons(ax_check, [L("显示 probe", "show probes")],
                         [state["show_probes"]])

    def on_toggle(_label):
        state["show_probes"] = not state["show_probes"]
        lp = scene.light_pos(torch.tensor(state["theta"])).numpy()
        redraw_all_overlays(lp)
        fig.canvas.draw_idle()

    check.on_clicked(on_toggle)

    out = args.out
    if out is None:
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "result_temporal_sh.png")
    fig.savefig(out, dpi=130)
    print(f"[save] {out}", flush=True)

    backend = matplotlib.get_backend().lower()
    if args.no_show or backend == "agg":
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":
    main()
