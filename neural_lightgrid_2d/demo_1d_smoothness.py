"""1D 演示：MLP 训练在离散点上，推理输出却是连续平滑曲线。

模拟 demo.py 里的"角点跳变"目标：阶跃 + 随机噪声。
对比不同 Fourier σ / 网络容量下的 MLP 输出, 直观展示"平滑"从何而来。
"""

from __future__ import annotations

import os

# 先 import demo, 它会在顶层跑 _pick_interactive_backend / stdout UTF-8 /
# CJK 字体注册, 处理 macOS/Windows/Linux 跨平台 backend 探测。
import demo  # 复用 demo.py 里的 _init_mlp / _mlp_forward / 等

import matplotlib
import matplotlib.pyplot as plt
import numpy as np


def encode(X: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """1D Fourier 编码: X (N,1), freqs (K,) → (N, 2K)"""
    proj = X * freqs[None, :]
    return np.concatenate([np.sin(proj), np.cos(proj)], axis=1)


def train_1d(
    x: np.ndarray,
    y: np.ndarray,
    hidden: int = 8,
    n_hidden: int = 2,
    n_freqs: int = 3,
    sigma: float = 2.5,
    weight_decay: float = 1e-3,
    steps: int = 4000,
    lr: float = 0.02,
    seed: int = 0,
) -> tuple[list[dict], np.ndarray]:
    rng = np.random.default_rng(seed)
    freqs = sigma * 2.0 ** np.arange(n_freqs) if n_freqs > 0 else np.array([])
    in_dim = 2 * n_freqs if n_freqs > 0 else 1
    X = x.reshape(-1, 1)
    X_enc = encode(X, freqs) if n_freqs > 0 else X
    layers = demo._init_mlp(in_dim, hidden, 1, n_hidden, rng)
    y2 = y.reshape(-1, 1)
    N = max(1, len(y))
    for step in range(steps):
        cur_lr = lr * (0.5 ** (step // max(1, steps // 3)))
        out, zs, acts = demo._mlp_forward(layers, X_enc)
        err = out - y2
        grads = demo._mlp_backward(layers, zs, acts, 2 * err / N)
        demo._mlp_apply_grads(layers, grads, cur_lr, weight_decay=weight_decay)
    return layers, freqs


def predict_1d(
    layers: list[dict], freqs: np.ndarray, x: np.ndarray
) -> np.ndarray:
    X = x.reshape(-1, 1)
    X_enc = encode(X, freqs) if len(freqs) > 0 else X
    out, _, _ = demo._mlp_forward(layers, X_enc)
    return out.ravel()


def main() -> None:
    rng = np.random.default_rng(0)
    # 训练点: 30 个"角点跳变"目标
    n_train = 30
    x_train = np.sort(rng.uniform(0, 1, size=n_train))
    # GT 是阶跃 + 局部噪声 (模拟 SLSQP 角点解的跳变)
    y_train = np.where(x_train < 0.5, 0.05, 0.95)
    y_train += rng.normal(0, 0.08, size=n_train)
    y_train = np.clip(y_train, 0, 1)
    # 推理用 500 个密集点
    x_dense = np.linspace(0, 1, 500)

    configs = [
        # (name, hidden, n_hidden, n_freqs, sigma, weight_decay, steps)
        ("8×2  σ=2.5  WD=1e-3 (默认)", 8, 2, 3, 2.5, 1e-3, 4000),
        ("8×2  σ=2.5  WD=0    (无正则)", 8, 2, 3, 2.5, 0.0,   4000),
        ("8×2  σ=8.0  WD=0    (高频)",   8, 2, 3, 8.0, 0.0,   4000),
        ("64×4 σ=2.5  WD=0    (大网络)", 64, 4, 3, 2.5, 0.0,  4000),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, cfg in zip(axes, configs):
        name, hidden, n_hidden, n_freqs, sigma, wd, steps = cfg
        layers, freqs = train_1d(
            x_train, y_train,
            hidden=hidden, n_hidden=n_hidden,
            n_freqs=n_freqs, sigma=sigma,
            weight_decay=wd, steps=steps, lr=0.02, seed=0,
        )
        y_pred = predict_1d(layers, freqs, x_dense)
        ax.plot(x_dense, np.where(x_dense < 0.5, 0.05, 0.95),
                "k--", lw=1.2, label="目标阶跃 (无噪声)")
        ax.plot(x_train, y_train, "o", color="red", ms=5,
                mec="darkred", mew=0.4, label="训练点 (带噪声)")
        ax.plot(x_dense, y_pred, "b-", lw=2.0, label="MLP 推理曲线")
        ax.set_title(name, fontsize=11)
        ax.set_ylim(-0.1, 1.2)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=9)

    fig.suptitle("MLP 从离散训练点 → 连续平滑推理 (1D 直观验证)",
                 fontsize=13)
    fig.tight_layout()
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(out_dir, "result_1d.png")
    plt.savefig(out, dpi=140)
    print(f"已保存: {out}")
    if matplotlib.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()
