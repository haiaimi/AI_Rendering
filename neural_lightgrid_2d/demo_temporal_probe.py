"""
Temporal Probe Compression Demo
================================

场景:
    2D 室内 [0, 1] x [0, 1] (image 坐标系: y 向下, 0=顶, 1=底)
    - 顶部光源沿半圆弧运动 (theta in [0, pi])
    - 中部一个 Box 作为 occluder
    - 8x8 probe 网格铺满场景
    - 12 个时间段烘焙 baseline

三种渲染:
    GT      每像素直接 ray-trace (光源 + Box 遮挡 + 距离衰减)
    PRT     12 时间段 baked, 在相邻 baked-theta 之间做线性插值
    Neural  per-probe latent + 共享 MLP + Fourier(theta), GPU forward

UI:
    matplotlib 滑动条调整 theta, 实时 GPU 渲染 3 个视图 + 误差图

依赖:
    torch (cuda 优先, cpu fallback)
    matplotlib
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
# matplotlib backend 选择 (参考 demo.py)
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
from matplotlib.widgets import Slider, CheckButtons  # noqa: E402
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
# torch / cuda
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
# 场景参数
# ---------------------------------------------------------------------------


@dataclass
class Scene:
    """所有几何参数 (在 image 坐标系下, y 向下, 范围 [0,1] x [0,1])"""

    # Box (occluder)
    box_min: Tuple[float, float] = (0.30, 0.50)
    box_max: Tuple[float, float] = (0.70, 0.62)

    # 半圆弧光源 (中心在场景上方, 沿半圆轨迹大范围摆动)
    arc_cx: float = 0.50
    arc_cy: float = 0.18
    arc_R: float = 0.32  # 半径 (大圆弧, x 范围 [0.18, 0.82] 几乎覆盖整个画面宽)
    light_intensity: float = 2.0
    light_falloff_scale: float = 0.45  # 越小衰减越快; falloff = 1/(1 + (d/scale)^2)

    # 面光源 (disc light) 软阴影参数
    light_radius: float = 0.03   # 光源圆盘半径 (0 = 点光源, 硬阴影)
    light_samples: int = 24      # 圆盘均匀采样数 (用于半影 / penumbra)

    # Probe 网格
    grid_n: int = 16

    # Baked time samples
    n_baked: int = 12

    def light_pos(self, theta: torch.Tensor) -> torch.Tensor:
        """theta in [0, pi]; 返回 (..., 2)
        theta=0 在右, theta=pi 在左, theta=pi/2 在顶 (满足从右到左过顶的半圆)
        """
        x = self.arc_cx + self.arc_R * torch.cos(theta)
        y = self.arc_cy - self.arc_R * torch.sin(theta)
        return torch.stack([x, y], dim=-1)

    def probe_positions(self, device: torch.device) -> torch.Tensor:
        """(N, 2), N = grid_n^2; 在 [0.05, 0.95]^2 内均匀分布"""
        lin = torch.linspace(0.05, 0.95, self.grid_n, device=device)
        ys, xs = torch.meshgrid(lin, lin, indexing="ij")
        return torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)

    def baked_thetas(self, device: torch.device) -> torch.Tensor:
        """(T,) 均匀分布于 [0, pi]"""
        return torch.linspace(0.0, math.pi, self.n_baked, device=device)


# ---------------------------------------------------------------------------
# Visibility & shading (全部 GPU 向量化)
# ---------------------------------------------------------------------------


_DISK_CACHE: dict = {}


def get_disk_samples(n: int, device: torch.device,
                     dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """单位圆盘内均匀采样 (Vogel / sunflower 模式), 输出 (n, 2).
    缓存到全局 dict, 不重复生成.
    """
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
    """Slab test: 从 p0 到 p1 的线段是否被 AABB 遮挡 (相交 -> 阻塞).
    p0, p1 shape (..., 2); bmin/bmax shape (2,)
    return bool shape (...,)
    """
    d = p1 - p0
    eps = 1e-7
    inv_d = 1.0 / torch.where(torch.abs(d) < eps,
                              torch.full_like(d, eps),
                              d)
    t_min = (bmin - p0) * inv_d
    t_max = (bmax - p0) * inv_d
    tnear = torch.minimum(t_min, t_max)
    tfar = torch.maximum(t_min, t_max)
    t_enter = tnear.max(dim=-1).values
    t_exit = tfar.min(dim=-1).values
    return (t_enter < t_exit) & (t_exit > 0.0) & (t_enter < 1.0)


def shade(p: torch.Tensor, light_pos: torch.Tensor,
          scene: Scene, bmin_t: torch.Tensor, bmax_t: torch.Tensor,
          light_disk: torch.Tensor | None = None) -> torch.Tensor:
    """每点 -> 光源 标量光照值 (visibility * intensity * falloff).
    p shape (..., 2); light_pos shape (2,) 或 broadcastable to p[..., 2];
    light_disk: (S, 2) 单位圆盘采样, 启用软阴影 (面光源).
                None 或 light_radius<=0 时退化为点光源.
    return (...,) float
    """
    if light_pos.dim() == 1:
        light_b = light_pos.expand_as(p)
    else:
        light_b = light_pos.expand_as(p)

    if light_disk is not None and scene.light_radius > 0 and light_disk.shape[0] > 1:
        S = light_disk.shape[0]
        # 在 light_b 周围生成 S 个采样点
        # p: (..., 2)  →  (..., 1, 2)  →  (..., S, 2)
        p_exp = p.unsqueeze(-2).expand(*p.shape[:-1], S, 2)
        # samples_off: (S, 2) → broadcast to (..., S, 2) via light_b unsqueeze
        light_pts = light_b.unsqueeze(-2) + scene.light_radius * light_disk
        light_pts = light_pts.expand(*p.shape[:-1], S, 2)
        blocked = segment_box_blocked(p_exp, light_pts, bmin_t, bmax_t)
        diff = light_pts - p_exp
        d2 = (diff * diff).sum(dim=-1)
        falloff = 1.0 / (1.0 + d2 / (scene.light_falloff_scale ** 2))
        per = scene.light_intensity * falloff * (~blocked).float()
        return per.mean(dim=-1)
    else:
        # point light fast-path
        blocked = segment_box_blocked(p, light_b, bmin_t, bmax_t)
        diff = light_b - p
        d2 = (diff * diff).sum(dim=-1)
        falloff = 1.0 / (1.0 + d2 / (scene.light_falloff_scale ** 2))
        return scene.light_intensity * falloff * (~blocked).float()


def render_gt_image(theta: torch.Tensor, H: int, W: int,
                    scene: Scene, bmin_t: torch.Tensor, bmax_t: torch.Tensor,
                    device: torch.device) -> torch.Tensor:
    """GT: 每像素直接 ray-trace, 返回 (H, W). 自动使用面光源多采样."""
    lin_x = torch.linspace(0.0, 1.0, W, device=device)
    lin_y = torch.linspace(0.0, 1.0, H, device=device)
    yy, xx = torch.meshgrid(lin_y, lin_x, indexing="ij")
    p = torch.stack([xx, yy], dim=-1)  # (H, W, 2)
    light_pos = scene.light_pos(theta)
    light_disk = (get_disk_samples(scene.light_samples, device)
                  if scene.light_radius > 0 else None)
    return shade(p, light_pos, scene, bmin_t, bmax_t, light_disk=light_disk)


# ---------------------------------------------------------------------------
# Baking
# ---------------------------------------------------------------------------


def bake_probes(scene: Scene, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """烘焙 T 个时间段的 probe 光强 (自动使用面光源多采样).
    return:
        probe_pos:    (N, 2)
        baked_thetas: (T,)
        baked_vals:   (N, T)
    """
    probe_pos = scene.probe_positions(device)        # (N, 2)
    baked_thetas = scene.baked_thetas(device)        # (T,)
    bmin_t = torch.tensor(scene.box_min, device=device, dtype=torch.float32)
    bmax_t = torch.tensor(scene.box_max, device=device, dtype=torch.float32)
    light_positions = scene.light_pos(baked_thetas)  # (T, 2)
    N = probe_pos.shape[0]
    T = baked_thetas.shape[0]
    p_b = probe_pos[:, None, :].expand(N, T, 2)
    l_b = light_positions[None, :, :].expand(N, T, 2)
    light_disk = (get_disk_samples(scene.light_samples, device)
                  if scene.light_radius > 0 else None)
    vals = shade(p_b, l_b, scene, bmin_t, bmax_t, light_disk=light_disk)
    return probe_pos, baked_thetas, vals


# ---------------------------------------------------------------------------
# PRT 线性插值 (沿 baked theta 维)
# ---------------------------------------------------------------------------


def prt_lookup(baked_vals: torch.Tensor, baked_thetas: torch.Tensor,
               theta: torch.Tensor) -> torch.Tensor:
    """在 baked_thetas (T,) 之间线性插值, 得到当前 theta 下的 (N,) probe 值.
    baked_vals shape (N, T).
    """
    T = baked_thetas.shape[0]
    if theta.dim() == 0:
        theta_v = theta.item()
    else:
        theta_v = float(theta)
    t_min = float(baked_thetas[0])
    t_max = float(baked_thetas[-1])
    if theta_v <= t_min:
        return baked_vals[:, 0]
    if theta_v >= t_max:
        return baked_vals[:, -1]
    pos = (theta_v - t_min) / (t_max - t_min) * (T - 1)
    i0 = int(math.floor(pos))
    i1 = min(i0 + 1, T - 1)
    w = pos - i0
    return baked_vals[:, i0] * (1.0 - w) + baked_vals[:, i1] * w


# ---------------------------------------------------------------------------
# Neural model: per-probe latent + shared MLP + Fourier(theta)
# ---------------------------------------------------------------------------


class NeuralProbeRelight(nn.Module):
    """共享 MLP, probe 特征可选: latent / 坐标 / 坐标-Fourier

    probe_encoding:
        - "latent":        per-probe 可学嵌入 (默认, 流派 B: 表征学习)
        - "coord":         直接用 probe (x, y) 坐标作输入 (不可学)
        - "coord-fourier": probe 坐标 + NeRF 风格 Fourier 编码 (隐式神经表示 INR)

    theta_encoding:
        - "linear":  1 维 [θ/π]                              (最省, 但表达力弱)
        - "sincos":  2 维 [sin(θ), cos(θ)]                   (推荐: 周期对称, 不含冗余)
        - "raw":     3 维 [θ/π, sin(θ), cos(θ)]              (3 个特征, 当前默认)
        - "fourier": 2*freq_bands 维 NeRF 风格 (高频, 易过拟)
    """
    def __init__(self, num_probes: int, probe_pos: torch.Tensor | None = None,
                 latent_dim: int = 2,
                 probe_encoding: str = "latent",
                 probe_freq_bands: int = 6,
                 freq_bands: int = 2, hidden: int = 16,
                 theta_encoding: str = "raw",
                 num_hidden_layers: int = 2):
        super().__init__()
        self.num_probes = num_probes
        self.latent_dim = latent_dim
        self.probe_encoding = probe_encoding
        self.probe_freq_bands = probe_freq_bands
        self.freq_bands = freq_bands
        self.hidden = hidden
        self.theta_encoding = theta_encoding
        self.num_hidden_layers = num_hidden_layers

        # ---- Probe 特征侧 ----
        if probe_encoding == "latent":
            self.latents = nn.Parameter(torch.randn(num_probes, latent_dim) * 0.1)
            self.probe_enc_dim = latent_dim
        elif probe_encoding == "coord":
            assert probe_pos is not None, "coord 模式必须传 probe_pos"
            self.register_buffer("probe_pos_buf", probe_pos.detach().clone())
            self.probe_enc_dim = 2
        elif probe_encoding == "coord-fourier":
            assert probe_pos is not None, "coord-fourier 模式必须传 probe_pos"
            self.register_buffer("probe_pos_buf", probe_pos.detach().clone())
            self.probe_enc_dim = 2 * 2 * probe_freq_bands  # (x,y) × (sin,cos) × L
        else:
            raise ValueError(f"未知 probe_encoding: {probe_encoding}")

        # ---- Theta 编码侧 ----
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
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)

    def get_probe_features(self) -> torch.Tensor:
        """返回 (num_probes, probe_enc_dim) 作为 MLP 的 probe 端输入."""
        if self.probe_encoding == "latent":
            return self.latents
        elif self.probe_encoding == "coord":
            return self.probe_pos_buf
        else:  # coord-fourier
            freqs = (2.0 ** torch.arange(self.probe_freq_bands,
                                         device=self.probe_pos_buf.device,
                                         dtype=self.probe_pos_buf.dtype)) * math.pi
            x = self.probe_pos_buf.unsqueeze(-1) * freqs  # (N, 2, L)
            enc = torch.cat([torch.cos(x), torch.sin(x)], dim=-1)  # (N, 2, 2L)
            return enc.reshape(self.num_probes, -1)

    def encode_theta(self, theta: torch.Tensor) -> torch.Tensor:
        """theta shape (...,) -> (..., enc_dim)"""
        if self.theta_encoding == "linear":
            return (theta.unsqueeze(-1) / math.pi)
        elif self.theta_encoding == "sincos":
            return torch.cat([torch.sin(theta).unsqueeze(-1),
                              torch.cos(theta).unsqueeze(-1)], dim=-1)
        elif self.theta_encoding == "raw":
            t01 = theta.unsqueeze(-1) / math.pi
            return torch.cat([t01,
                              torch.sin(theta).unsqueeze(-1),
                              torch.cos(theta).unsqueeze(-1)], dim=-1)
        else:
            # Fourier: [1π, 2π, 4π, ...]
            freqs = (2.0 ** torch.arange(self.freq_bands, device=theta.device, dtype=theta.dtype)) * math.pi
            x = theta.unsqueeze(-1) * freqs
            return torch.cat([torch.cos(x), torch.sin(x)], dim=-1)

    def forward(self, theta: torch.Tensor) -> torch.Tensor:
        """theta scalar -> (num_probes,)
           theta (T,)   -> (num_probes, T)
        """
        probe_feat = self.get_probe_features()  # (N, probe_enc_dim)
        if theta.dim() == 0:
            theta_enc = self.encode_theta(theta)              # (2F,) 或 (3,)
            x = torch.cat([probe_feat,
                           theta_enc.unsqueeze(0).expand(self.num_probes, -1)], dim=-1)
            return self.net(x).squeeze(-1)
        else:
            T = theta.shape[0]
            theta_enc = self.encode_theta(theta)              # (T, 2F)
            rep = probe_feat.unsqueeze(1).expand(-1, T, -1)   # (N, T, D)
            enc = theta_enc.unsqueeze(0).expand(self.num_probes, -1, -1)  # (N, T, 2F)
            x = torch.cat([rep, enc], dim=-1)                 # (N, T, D+2F)
            return self.net(x).squeeze(-1)                    # (N, T)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_brick_probe_indices(grid_n: int, brick_size: int) -> list[torch.Tensor]:
    """把 grid_n×grid_n probe 网格切成 brick_size×brick_size 的 brick, 返回每 brick 的全局 probe 索引."""
    if grid_n % brick_size != 0:
        raise ValueError(f"grid_n={grid_n} 必须能被 brick_size={brick_size} 整除")
    n_side = grid_n // brick_size
    out: list[torch.Tensor] = []
    for br in range(n_side):
        for bc in range(n_side):
            idx: list[int] = []
            for r in range(br * brick_size, (br + 1) * brick_size):
                for c in range(bc * brick_size, (bc + 1) * brick_size):
                    idx.append(r * grid_n + c)
            out.append(torch.tensor(idx, dtype=torch.long))
    return out


class BrickNeuralProbeRelight(nn.Module):
    """Per-brick 独立小 MLP (Batched + Halo + 4 种 probe 特征).

    probe_encoding:
        - "latent" + latent_share=False  (默认): 严格 per-brick latent
                                                  每 brick 持有 halo_P 个 latent
                                                  brick 完全自包含, streaming 友好
        - "latent" + latent_share=True             : 跨 brick 共享 latent table
                                                  存储省 (halo 重叠区共享 latent)
                                                  brick 间隐性耦合
        - "coord"                                  : brick 内归一化坐标 (无 latent)
        - "coord-fourier"                          : Fourier 编码 brick 内坐标 (无 latent)
                                                  零额外存储, MLP weights 就是全部信息
    """
    def __init__(self, grid_n: int, brick_size: int = 4, halo: int = 1,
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
        self.brick_size = brick_size
        self.halo = halo
        self.brick_size_halo = brick_size + 2 * halo
        self.halo_P = self.brick_size_halo ** 2
        self.central_P = brick_size ** 2
        self.num_probes = grid_n * grid_n
        self.probes_per_brick = self.halo_P
        self.n_bricks = (grid_n // brick_size) ** 2
        self.latent_dim = latent_dim
        self.hidden = hidden
        self.theta_encoding = theta_encoding
        self.freq_bands = freq_bands
        self.num_hidden_layers = num_hidden_layers
        self.probe_encoding = probe_encoding
        self.probe_freq_bands = probe_freq_bands
        self.latent_share = latent_share

        # ---- Theta 编码维度 ----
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

        # ---- Probe 特征侧 ----
        if probe_encoding == "latent":
            if latent_share:
                # 跨 brick 共享: 全局 latent table, halo 区域 gather 邻居 latent
                self.latents_global = nn.Parameter(
                    torch.randn(self.num_probes, latent_dim) * 0.1)
            else:
                # 严格 per-brick 独立: 每 brick 持有自己的 halo_P 个 latent
                self.latents_b = nn.Parameter(
                    torch.randn(B, hP, latent_dim) * 0.1)
            self.probe_enc_dim = latent_dim
        elif probe_encoding == "coord":
            local_coords = self._build_local_coords(brick_size, halo)  # (hP, 2)
            self.register_buffer("local_coords", local_coords)
            self.probe_enc_dim = 2
        elif probe_encoding == "coord-fourier":
            local_coords = self._build_local_coords(brick_size, halo)
            self.register_buffer("local_coords", local_coords)
            self.probe_enc_dim = 2 * 2 * probe_freq_bands  # (x,y) × (sin,cos) × L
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
        self.W_out, self.b_out = _stack_linears(H, 1)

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
        """每 brick 内的归一化坐标. 中央 brick_size×brick_size probe 坐标在 [0,1]^2,
        halo 区域坐标延伸出去 (负值或 >1).
        所有 brick 用同一份 local_coords (B 维由 expand 提供, 节省内存).
        """
        coords = []
        bs = brick_size
        for r in range(-halo, bs + halo):
            for c in range(-halo, bs + halo):
                cy = (r + 0.5) / bs
                cx = (c + 0.5) / bs
                coords.append([cx, cy])
        return torch.tensor(coords, dtype=torch.float32)  # (hP, 2)

    def get_probe_features(self) -> torch.Tensor:
        """返回 (B, hP, probe_enc_dim) 给 MLP 用作 probe 端输入."""
        B = self.n_bricks
        hP = self.halo_P
        if self.probe_encoding == "latent":
            if self.latent_share:
                return self.latents_global[self.halo_idx]   # (B, hP, L)
            else:
                return self.latents_b                       # (B, hP, L)
        elif self.probe_encoding == "coord":
            return self.local_coords.unsqueeze(0).expand(B, -1, -1)  # (B, hP, 2)
        else:  # coord-fourier
            coords = self.local_coords                                 # (hP, 2)
            freqs = (2.0 ** torch.arange(self.probe_freq_bands,
                                          device=coords.device,
                                          dtype=coords.dtype)) * math.pi
            x_enc = coords.unsqueeze(-1) * freqs                       # (hP, 2, F)
            enc = torch.cat([torch.cos(x_enc), torch.sin(x_enc)], dim=-1)  # (hP, 2, 2F)
            enc = enc.reshape(hP, -1)                                  # (hP, 4F)
            return enc.unsqueeze(0).expand(B, -1, -1)                  # (B, hP, 4F)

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
        scalar = (theta.dim() == 0)
        theta_enc = self.encode_theta(theta)              # (T, theta_enc_dim)
        T = theta_enc.shape[0]
        B = self.n_bricks
        hP = self.halo_P

        probe_feat = self.get_probe_features()             # (B, hP, probe_enc_dim)
        lat = probe_feat.unsqueeze(2).expand(B, hP, T, -1)
        enc = theta_enc.view(1, 1, T, -1).expand(B, hP, T, -1)
        x = torch.cat([lat, enc], dim=-1).reshape(B, hP * T, -1)

        x = torch.bmm(x, self.W1) + self.b1
        x = F.silu(x)
        for Wm, bm in zip(self.W_mid, self.b_mid):
            x = torch.bmm(x, Wm) + bm
            x = F.silu(x)
        x = torch.bmm(x, self.W_out) + self.b_out
        x = x.squeeze(-1).reshape(B, hP, T)

        x_flat = x.reshape(B * hP, T)
        idx_flat = self.halo_idx.reshape(-1)
        out = torch.zeros(self.num_probes, T,
                          device=x_flat.device, dtype=x_flat.dtype)
        count = torch.zeros(self.num_probes,
                            device=x_flat.device, dtype=x_flat.dtype)
        out.scatter_add_(0, idx_flat.unsqueeze(-1).expand(-1, T), x_flat)
        count.scatter_add_(0, idx_flat,
                           torch.ones(B * hP, device=x_flat.device, dtype=x_flat.dtype))
        out = out / count.clamp(min=1.0).unsqueeze(-1)

        if scalar:
            return out.squeeze(-1)
        return out

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def per_brick_param_count(self) -> int:
        return self.param_count() // self.n_bricks

    def storage_breakdown(self) -> dict:
        """返回 latents / MLP 各自的 floats 数, 便于日志."""
        mlp = sum(p.numel() for n, p in self.named_parameters()
                  if not n.startswith("latents"))
        latent = self.param_count() - mlp
        return {"latents": latent, "MLP": mlp, "total": self.param_count()}


def train_neural(model: nn.Module, baked_vals: torch.Tensor,
                 baked_thetas: torch.Tensor, steps: int = 4000,
                 lr: float = 5e-3, verbose: bool = True,
                 smooth_w: float = 0.0, weight_decay: float = 1e-4,
                 space_smooth_w: float = 0.0, grid_n: int = None) -> None:
    """在 baked 数据上做监督训练. baked_vals (N, T), baked_thetas (T,)
    smooth_w > 0: theta 方向二阶差分, 惩罚时间方向震荡 (off-baked 平滑).
    space_smooth_w > 0: 空间方向二阶差分 (行/列相邻 probe), 惩罚 brick 边界跳变.
                        需要传 grid_n. 等同于对光场施加 Laplacian 平滑先验.
    weight_decay: AdamW 权重衰减, 抑制过拟合.
    """
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    log_every = max(steps // 10, 1)
    t_min = float(baked_thetas[0])
    t_max = float(baked_thetas[-1])
    t0 = time.time()
    for step in range(steps):
        pred = model(baked_thetas)            # (N, T)
        loss_data = F.mse_loss(pred, baked_vals)
        loss = loss_data
        if smooth_w > 0.0:
            n_sample = 32
            ts = torch.rand(n_sample, device=baked_thetas.device) * (t_max - t_min) + t_min
            ts = ts.sort().values
            preds = model(ts)                  # (N, n_sample)
            d2 = preds[:, 2:] - 2.0 * preds[:, 1:-1] + preds[:, :-2]
            loss_smooth = (d2 ** 2).mean()
            loss = loss + smooth_w * loss_smooth
        if space_smooth_w > 0.0 and grid_n is not None:
            # pred (N, T) -> (grid_n_rows, grid_n_cols, T)
            P = pred.view(grid_n, grid_n, -1)
            d2x = P[:, 2:, :] - 2.0 * P[:, 1:-1, :] + P[:, :-2, :]  # 行内 (沿 x)
            d2y = P[2:, :, :] - 2.0 * P[1:-1, :, :] + P[:-2, :, :]  # 列内 (沿 y)
            loss_space = (d2x ** 2).mean() + (d2y ** 2).mean()
            loss = loss + space_smooth_w * loss_space
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if verbose and (step % log_every == 0 or step == steps - 1):
            with torch.no_grad():
                rmse = torch.sqrt(loss_data).item()
            extras = []
            if smooth_w > 0:
                extras.append(f"smooth_w={smooth_w}")
            if space_smooth_w > 0:
                extras.append(f"space_smooth_w={space_smooth_w}")
            extra = ("  " + "  ".join(extras)) if extras else ""
            print(f"  [neural] step {step:5d}/{steps}  data_rmse={rmse:.5f}  "
                  f"lr={sched.get_last_lr()[0]:.2e}{extra}", flush=True)
    if verbose:
        print(f"  [neural] 训练耗时 {time.time()-t0:.2f}s", flush=True)
    model.eval()


# ---------------------------------------------------------------------------
# probe -> 像素 双线性插值 (用 grid_sample, 任意 H x W)
# ---------------------------------------------------------------------------


def probe_grid_to_image(probe_vals: torch.Tensor, grid_n: int,
                         H: int, W: int,
                         probe_xmin: float = 0.05, probe_xmax: float = 0.95,
                         probe_ymin: float = 0.05, probe_ymax: float = 0.95
                         ) -> torch.Tensor:
    """probe_vals (N,) (N = grid_n^2), 行主序按 (y 行, x 列). 双线性插值到 (H, W).
    probe 网格在 [probe_xmin..xmax] x [probe_ymin..ymax] 内.
    """
    g = probe_vals.reshape(1, 1, grid_n, grid_n)  # NCHW
    lin_x = torch.linspace(0.0, 1.0, W, device=probe_vals.device)
    lin_y = torch.linspace(0.0, 1.0, H, device=probe_vals.device)
    yy, xx = torch.meshgrid(lin_y, lin_x, indexing="ij")
    # 把场景坐标 [0,1] 映射到 grid_sample 的 [-1, 1] (相对 probe 边界)
    u = (xx - probe_xmin) / (probe_xmax - probe_xmin)  # [0..1] within probe area
    v = (yy - probe_ymin) / (probe_ymax - probe_ymin)
    u = u * 2.0 - 1.0
    v = v * 2.0 - 1.0
    grid = torch.stack([u, v], dim=-1).unsqueeze(0)  # (1, H, W, 2)
    out = F.grid_sample(g, grid, mode="bilinear",
                        padding_mode="border", align_corners=True)
    return out.squeeze(0).squeeze(0)


# ---------------------------------------------------------------------------
# 存储成本对比
# ---------------------------------------------------------------------------


def storage_floats_baked(scene: Scene) -> int:
    return scene.grid_n * scene.grid_n * scene.n_baked


def storage_floats_neural(model: nn.Module) -> int:
    """Neural 存储成本 (fp32 floats)."""
    if hasattr(model, "param_count"):
        return model.param_count()
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# 可视化叠加 (Box, 光源, probe)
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
    # 光源中心 marker
    ax.plot([light_xy[0]], [light_xy[1]], marker="*",
            markersize=14, markerfacecolor="#ffd24a",
            markeredgecolor="black", zorder=6)
    # 光源半径圆圈 (软阴影 disc)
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
    # brick 分割线 (仅 debug)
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
    parser.add_argument("--device", default="cuda",
                        choices=["cuda", "cpu"])
    parser.add_argument("--res", type=int, default=384,
                        help="渲染分辨率 (HxH)")
    parser.add_argument("--grid-n", type=int, default=16,
                        help="probe 网格分辨率 NxN (默认 16x16 = 256 个 probe)")
    parser.add_argument("--baked", type=int, default=12,
                        help="baked time samples 个数")
    parser.add_argument("--light-radius", type=float, default=0.03,
                        help="光源圆盘半径 (0 = 点光源 / 硬阴影; 推荐 0.02-0.06)")
    parser.add_argument("--light-samples", type=int, default=24,
                        help="光源圆盘采样数 (软阴影质量; 推荐 16-32)")
    parser.add_argument("--latent-dim", type=int, default=2)
    parser.add_argument("--probe-encoding",
                        choices=["latent", "coord", "coord-fourier"],
                        default="latent",
                        help="probe 端特征: latent (可学嵌入) / coord (硬坐标) / coord-fourier (NeRF 风格)")
    parser.add_argument("--probe-freqs", type=int, default=6,
                        help="probe Fourier 频带数 (仅 probe-encoding=coord-fourier 生效)")
    parser.add_argument("--theta-encoding",
                        choices=["linear", "sincos", "raw", "fourier"],
                        default="sincos",
                        help="theta 编码: linear(1维) / sincos(2维, 推荐) / raw(3维) / fourier(2L 维)")
    parser.add_argument("--freqs", type=int, default=2,
                        help="Fourier(theta) 频带数 (仅 theta-encoding=fourier 生效)")
    parser.add_argument("--hidden", type=int, default=None,
                        help="MLP 隐藏层宽度 (global 默认 16; brick-mode 默认 4)")
    parser.add_argument("--layers", type=int, default=None,
                        help="MLP 隐藏层数量 (global 默认 2; brick-mode 默认 1)")
    parser.add_argument("--brick-mode", action="store_true",
                        help="按 brick 独立训练小 MLP (每 brick_size×brick_size probe 一组网络)")
    parser.add_argument("--brick-size", type=int, default=4,
                        help="brick 边长 (probe 数); 16×16 grid + brick-size=4 → 16 个 brick")
    parser.add_argument("--brick-halo", type=int, default=1,
                        help="brick halo 圈数 (0=无 overlap, 1=外扩 1 圈, 推荐 1)")
    parser.add_argument("--brick-latent-share", action="store_true",
                        help="brick 模式下 latent 跨 brick 共享 (默认: 每 brick 独立持有)")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--smooth-w", type=float, default=0.0,
                        help="MLP smoothness 正则权重 (惩罚 baked 间二阶差分, 缓解 overfit)")
    parser.add_argument("--space-smooth-w", type=float, default=0.0,
                        help="空间方向二阶差分正则权重 (惩罚相邻 probe 跳变, 修 brick 边界)")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--show-probes", action="store_true",
                        help="启动时显示 probe debug 圆点 (默认隐藏, UI 内可随时切换)")
    parser.add_argument("--no-show", action="store_true",
                        help="不弹窗 (仅保存图)")
    parser.add_argument("--out", default=None,
                        help="保存图路径 (默认脚本同目录 result_temporal.png)")
    args = parser.parse_args()

    if args.hidden is None:
        args.hidden = 4 if args.brick_mode else 16
    if args.layers is None:
        args.layers = 1 if args.brick_mode else 2

    device = resolve_device(args.device)
    print(f"[device] {device}", flush=True)

    scene = Scene(grid_n=args.grid_n, n_baked=args.baked,
                  light_radius=args.light_radius,
                  light_samples=args.light_samples)

    bmin_t = torch.tensor(scene.box_min, device=device, dtype=torch.float32)
    bmax_t = torch.tensor(scene.box_max, device=device, dtype=torch.float32)

    # ---- 烘焙 ----
    t0 = time.time()
    probe_pos, baked_thetas, baked_vals = bake_probes(scene, device)
    print(f"[bake] {scene.grid_n}x{scene.grid_n} probe x {scene.n_baked} baked "
          f"在 {time.time()-t0:.2f}s 内完成", flush=True)

    # ---- 训练 Neural ----
    if args.brick_mode:
        if scene.grid_n % args.brick_size != 0:
            raise ValueError(f"grid_n={scene.grid_n} 必须能被 brick_size={args.brick_size} 整除")
        model = BrickNeuralProbeRelight(
            grid_n=scene.grid_n,
            brick_size=args.brick_size,
            halo=args.brick_halo,
            latent_dim=args.latent_dim,
            hidden=args.hidden,
            theta_encoding=args.theta_encoding,
            freq_bands=args.freqs,
            num_hidden_layers=args.layers,
            probe_encoding=args.probe_encoding,
            probe_freq_bands=args.probe_freqs,
            latent_share=args.brick_latent_share,
        ).to(device)
        per_brick = model.per_brick_param_count()
        bd = model.storage_breakdown()
        if args.probe_encoding == "latent":
            mode_tag = "latent-shared" if args.brick_latent_share else "latent-indep"
        else:
            mode_tag = args.probe_encoding
        print(f"[neural/brick] {model.n_bricks} bricks × {model.central_P} central "
              f"(+{model.halo_P - model.central_P} halo) probes/brick  "
              f"params = {bd['total']} floats  (latents {bd['latents']}, MLP {bd['MLP']})  "
              f"per-brick {per_brick}  hidden={args.hidden}  layers={args.layers}  "
              f"halo={args.brick_halo}  probe_enc={mode_tag} (dim={model.probe_enc_dim})",
              flush=True)
    else:
        model = NeuralProbeRelight(num_probes=probe_pos.shape[0],
                                    probe_pos=probe_pos,
                                    latent_dim=args.latent_dim,
                                    probe_encoding=args.probe_encoding,
                                    probe_freq_bands=args.probe_freqs,
                                    freq_bands=args.freqs,
                                    hidden=args.hidden,
                                    theta_encoding=args.theta_encoding,
                                    num_hidden_layers=args.layers).to(device)
        latents_count = model.latents.numel() if hasattr(model, "latents") else 0
        mlp_count = model.param_count() - latents_count
        print(f"[neural] params = {model.param_count()} floats "
              f"(latents {latents_count}, MLP {mlp_count})  "
              f"probe_encoding={args.probe_encoding} (enc_dim={model.probe_enc_dim})  "
              f"theta_encoding={args.theta_encoding}  hidden={args.hidden}  layers={args.layers}",
              flush=True)
    train_neural(model, baked_vals, baked_thetas, steps=args.steps, lr=5e-3,
                 smooth_w=args.smooth_w, weight_decay=args.weight_decay,
                 space_smooth_w=args.space_smooth_w, grid_n=scene.grid_n)

    # ---- 训练后 RMSE: 在 baked 节点上 ----
    with torch.no_grad():
        pred_baked = model(baked_thetas)
        train_rmse = torch.sqrt(F.mse_loss(pred_baked, baked_vals)).item()
    # ---- 在 baked 节点之间的 "中间" 角度上算 RMSE: PRT vs Neural vs GT (probe) ----
    with torch.no_grad():
        T = scene.n_baked
        mid_thetas = (baked_thetas[:-1] + baked_thetas[1:]) * 0.5  # 11 个中点
        light_mid = scene.light_pos(mid_thetas)                   # (M, 2)
        N = probe_pos.shape[0]
        M = mid_thetas.shape[0]
        p_b = probe_pos[:, None, :].expand(N, M, 2)
        l_b = light_mid[None, :, :].expand(N, M, 2)
        light_disk_eval = (get_disk_samples(scene.light_samples, device)
                           if scene.light_radius > 0 else None)
        gt_probe_mid = shade(p_b, l_b, scene, bmin_t, bmax_t,
                             light_disk=light_disk_eval)        # (N, M)
        prt_mid = torch.stack([prt_lookup(baked_vals, baked_thetas, t) for t in mid_thetas], dim=-1)
        neural_mid = model(mid_thetas)
        prt_rmse_mid = torch.sqrt(((prt_mid - gt_probe_mid) ** 2).mean()).item()
        neural_rmse_mid = torch.sqrt(((neural_mid - gt_probe_mid) ** 2).mean()).item()
    print(f"[eval] 在 baked 中点 (off-baked) 角度上 probe-RMSE: "
          f"PRT={prt_rmse_mid:.5f}  Neural={neural_rmse_mid:.5f}", flush=True)

    # ---- 存储成本 ----
    baked_floats = storage_floats_baked(scene)
    neural_floats = storage_floats_neural(model)
    print(f"[storage] baked-PRT = {baked_floats} floats ({baked_floats*4} bytes, fp32)", flush=True)
    print(f"[storage] neural    = {neural_floats} floats ({neural_floats*4} bytes, fp32)", flush=True)
    if neural_floats < baked_floats:
        print(f"[storage] neural / baked = {neural_floats/baked_floats:.2f}  "
              f"(压缩 {baked_floats/neural_floats:.2f}x)", flush=True)
    else:
        print(f"[storage] neural 反而比 baked 多 {neural_floats - baked_floats} floats", flush=True)

    # ---- UI ----
    H = W = int(args.res)

    state = {"theta": math.pi / 2.0, "show_probes": bool(args.show_probes)}

    probe_pos_np = to_numpy_image(probe_pos)

    fig = plt.figure(figsize=(14, 5.8))
    ax_gt = fig.add_subplot(1, 4, 1)
    ax_prt = fig.add_subplot(1, 4, 2)
    ax_nn = fig.add_subplot(1, 4, 3)
    ax_err = fig.add_subplot(1, 4, 4)
    for ax in (ax_gt, ax_prt, ax_nn, ax_err):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(0, 1)
        ax.set_ylim(1, 0)  # image 坐标系: y 向下
        ax.set_aspect("equal")
    ax_gt.set_title(L("GT (per-pixel ray-trace)", "GT (per-pixel ray-trace)"))
    ax_prt.set_title(L(f"PRT ({scene.n_baked} baked + 线性插值)",
                       f"PRT ({scene.n_baked} baked + linear interp)"))
    ax_nn.set_title(L(
        f"Neural (per-brick {args.brick_size}×{args.brick_size}+h{args.brick_halo})"
        if args.brick_mode else "Neural (MLP query)",
        f"Neural (per-brick {args.brick_size}×{args.brick_size}+h{args.brick_halo})"
        if args.brick_mode else "Neural (MLP query)"))
    ax_err.set_title(L("|Neural - GT| (误差)", "|Neural - GT| (error)"))

    plt.subplots_adjust(left=0.04, right=0.99, bottom=0.22, top=0.85,
                        wspace=0.08)

    # 第一次渲染
    def render_all(theta_val: float):
        theta_t = torch.tensor(theta_val, device=device, dtype=torch.float32)
        with torch.no_grad():
            gt_img = render_gt_image(theta_t, H, W, scene, bmin_t, bmax_t, device)
            prt_probe = prt_lookup(baked_vals, baked_thetas, theta_t)
            prt_img = probe_grid_to_image(prt_probe, scene.grid_n, H, W)
            nn_probe = model(theta_t)
            nn_img = probe_grid_to_image(nn_probe, scene.grid_n, H, W)
        return gt_img, prt_img, nn_img

    gt_img, prt_img, nn_img = render_all(state["theta"])
    err_img = (nn_img - gt_img).abs()

    vmax = float(max(gt_img.max(), prt_img.max(), nn_img.max())) * 1.0 + 1e-6
    vmax_err = float(max(err_img.max().item(), 0.1)) * 0.6 + 1e-6

    im_gt = ax_gt.imshow(to_numpy_image(gt_img), extent=(0, 1, 1, 0),
                          cmap="inferno", vmin=0.0, vmax=vmax)
    im_prt = ax_prt.imshow(to_numpy_image(prt_img), extent=(0, 1, 1, 0),
                          cmap="inferno", vmin=0.0, vmax=vmax)
    im_nn = ax_nn.imshow(to_numpy_image(nn_img), extent=(0, 1, 1, 0),
                         cmap="inferno", vmin=0.0, vmax=vmax)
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
        # GT 视图永远不画 probe (避免遮挡参考结果); 其他三视图遵循 state["show_probes"]
        show_p = state["show_probes"] and (key != "gt")
        brick_sz = args.brick_size if (args.brick_mode and show_p) else 0
        draw_overlay(ax, scene, (light_xy_arr[0], light_xy_arr[1]),
                     show_probe=show_p,
                     probe_xy=probe_pos_np,
                     brick_size=brick_sz)
        after = list(ax.patches) + list(ax.lines) + list(ax.collections)
        overlays_drawn[key] = [a for a in after if a not in before]

    def redraw_all_overlays(light_xy_arr):
        redraw_overlay(ax_gt, "gt", light_xy_arr)
        redraw_overlay(ax_prt, "prt", light_xy_arr)
        redraw_overlay(ax_nn, "nn", light_xy_arr)
        redraw_overlay(ax_err, "err", light_xy_arr)

    redraw_all_overlays(light_xy)

    # 统计文字
    info_text = fig.text(0.5, 0.93, "",
                         ha="center", va="center", fontsize=11)

    def update_info(theta_val: float, gt_img, prt_img, nn_img):
        prt_rmse = torch.sqrt(((prt_img - gt_img) ** 2).mean()).item()
        nn_rmse = torch.sqrt(((nn_img - gt_img) ** 2).mean()).item()
        info_text.set_text(
            L(f"θ = {math.degrees(theta_val):5.1f}°  |  "
              f"图像 RMSE  PRT={prt_rmse:.4f}  Neural={nn_rmse:.4f}  |  "
              f"存储  PRT={baked_floats} floats   Neural={neural_floats} floats "
              f"(压缩 {baked_floats/max(neural_floats,1):.2f}×)",
              f"θ = {math.degrees(theta_val):5.1f}°  |  "
              f"RMSE  PRT={prt_rmse:.4f}  Neural={nn_rmse:.4f}  |  "
              f"storage  PRT={baked_floats}f  Neural={neural_floats}f "
              f"(x{baked_floats/max(neural_floats,1):.2f})"))

    update_info(state["theta"], gt_img, prt_img, nn_img)

    # Slider
    ax_slider = plt.axes([0.18, 0.07, 0.65, 0.04])
    slider = Slider(ax_slider, L("光源 θ (deg)", "Light θ (deg)"),
                    0.0, 180.0, valinit=math.degrees(state["theta"]))

    last_update_time = [0.0]

    def on_slider(val):
        now = time.time()
        if now - last_update_time[0] < 0.015:
            return
        last_update_time[0] = now
        theta_val = math.radians(slider.val)
        state["theta"] = theta_val
        gt_img2, prt_img2, nn_img2 = render_all(theta_val)
        err_img2 = (nn_img2 - gt_img2).abs()
        im_gt.set_data(to_numpy_image(gt_img2))
        im_prt.set_data(to_numpy_image(prt_img2))
        im_nn.set_data(to_numpy_image(nn_img2))
        im_err.set_data(to_numpy_image(err_img2))

        lp = scene.light_pos(torch.tensor(theta_val)).numpy()
        redraw_all_overlays(lp)
        update_info(theta_val, gt_img2, prt_img2, nn_img2)
        fig.canvas.draw_idle()

    slider.on_changed(on_slider)

    # ---- Probe 显示开关 (UI checkbox) ----
    ax_check = plt.axes([0.86, 0.04, 0.12, 0.08])
    check = CheckButtons(ax_check,
                         [L("显示 probe", "show probes")],
                         [state["show_probes"]])

    def on_toggle_probes(_label):
        state["show_probes"] = not state["show_probes"]
        lp = scene.light_pos(torch.tensor(state["theta"])).numpy()
        redraw_all_overlays(lp)
        fig.canvas.draw_idle()

    check.on_clicked(on_toggle_probes)

    # 保存
    out = args.out
    if out is None:
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "result_temporal.png")
    fig.savefig(out, dpi=130)
    print(f"[save] {out}", flush=True)

    backend = matplotlib.get_backend().lower()
    if args.no_show or backend == "agg":
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":
    main()
