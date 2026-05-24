# 2D Neural Light Grid 漏光对比（简化版）

对应动视 SIGGRAPH 2024 *Neural Light Grid* 的核心思想：**把 probe 重建写成最小化问题，学习空间权重 Φ_p(x)，而不是固定双线性插值。**

## 运行

```bash
cd neural_lightgrid_2d
pip install -r requirements.txt   # 或 python3 -m pip install --user -r requirements.txt
python3 demo.py
# 可选: --seed 0 --res 80 --train-res 25
```

输出图：`result.png`

## 场景

- 单位正方形，中间竖墙 `x=0.5`
- 左侧点光源，右侧应较暗
- **3×3 probe**，每 probe 烘焙 **2 阶球谐（3 系数）**
- Ground truth：2D 线段可见性 + 距离衰减 + 简单方向性

## 两种重建

| 方法 | 权重 |
|------|------|
| **双线性（漏光）** | 固定 `Φ_p =` 网格双线性，与几何无关 |
| **优化权重** | 对每个训练采样点 `x_i` 求 `w_p ≥ 0, Σw_p=1`，最小化 `(GT(x_i) - Σ w_p L_p(ω))²` |

高分辨率可视化时，用 IDW 在采样点之间插值权重场（演示用；完整版应对每个 probe 存连续 Φ_p）。

## 与 PPT 的对应关系

- ✅ 最小化重建误差（slide 46–49）
- ✅ Probe 存方向性光照（SH）
- ❌ 未做权重扩散生成
- ❌ 未做超网络；可选 `train_weight_mlp()` 拟合单 probe 权重
- ⚠️ 本 demo 在**离散采样点上逐点独立**解权重（目标可分离）；PPT 中对 8192 支持点的 Φ_p 是**全局耦合**再近似为独立扩散

## 文件

- `demo.py` — 主程序
- `result.png` — 运行后生成的对比图
