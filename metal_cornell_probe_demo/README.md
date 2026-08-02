# Cornell Probe Anti-Leak Demo

一个不依赖游戏引擎的原生 macOS Metal 实验，用于比较 Probe Offset、
DDGI depth visibility 与 EA/DICE GIBS 风格的 Surfel GI，并以 Path Tracing
作为 Ground Truth。

## 包含内容

- Cornell Box、短盒和高盒的原生 Metal 光栅化
- 可选冷色室外定向主光；默认关闭，使用 `--outdoor-light` 才会从
  `z < -1` 沿 `-Z → +Z` 略向下照射背墙
- 启动时 CPU path tracing 烘焙 8×8×8 个 L1 SH probes
- Probe volume 为 `x/z=[-1.25,1.25], y=[-0.25,2.25]`，超出
  `x/z=[-1,1], y=[0,2]` 的 Cornell Box 六个面各一层，用于观察墙内/墙外漏光
- 直接对 SH 3D 纹理做硬件 trilinear 采样
- 每个 probe cell 一块 5×5×5 Offset brick
- Offset 纹理使用 `RGBA8Snorm`，运行时只增加一次硬件 trilinear sample
- 按 4×4×4 Probe block 训练 Fourier MLP Offset：8×8×8 Probe volume 被分成
  2×2×2 个 block，每块使用一个独立的局部 expert，启动时解压到同规格 Offset 纹理
- 每个 Probe 烘焙一张 12×12 八面体深度图，以 `RG16F` 保存 `E[d]`、`E[d²]`
- DDGI 路径对周围 8 个 Probe 做 Chebyshev 可见性与 wrap-normal 加权
- GBuffer 先计算已有 Surfel 的屏幕覆盖，再以 16×16 tile 做 stochastic
  iterative gap filling，生成的 Surfel 登记到 16³ world-space cells
- 每个 Surfel 每帧发射 8 条 cosine-weighted rays；命中点计算直射并复用上一帧
  Surfel lighting，随时间形成多次回弹
- GBuffer 像素按所处 cell 查询 Surfel，执行距离、法线、平面深度权重、
  cell-average remainder 与同 cell irradiance sharing
- Naive / 解析 Offset / MLP Offset / DDGI / Surfel GI 五种路径即时切换
- 原生 Metal compute progressive Path Tracing Ground Truth（5 bounce + NEE）
- AppKit 浮动控制面板，所有对比功能均可点击切换

MLP 不会逐像素执行。8 个 `21→24→24→3` 局部 expert 只负责把压缩参数解压为
细分 Offset brick，逐像素路径与解析 Offset 完全相同。当前 7×7×7 cells、
每 cell 5³ texels 的完整 Offset atlas 是 35³ `RGBA8Snorm`（约 167.5 KiB）；
MLP 共 9,624 个 FP32 参数（约 37.6 KiB）。训练直接监督解析 Offset，但对其
六邻域高梯度 texel 做优先采样，并在线重采样当前最大残差。一次验证运行的
组合 RMSE 为 0.0180 个 Probe cell，约为 0.0064 个世界单位。

## 构建与运行

```bash
cd metal_cornell_probe_demo
chmod +x build.sh
./build.sh
./build/CornellProbeDemo
```

直接以 DDGI Chebyshev 模式启动：

```bash
./build/CornellProbeDemo --ddgi
```

直接以 MLP Offset 模式启动：

```bash
./build/CornellProbeDemo --mlp
```

直接以 Surfel GI 模式启动；第二条命令同时显示缓存中的 irradiance 球：

```bash
./build/CornellProbeDemo --surfel
./build/CornellProbeDemo --surfel --show-surfels
./build/CornellProbeDemo --surfel --show-surfels --surfel-debug-filtered
./build/CornellProbeDemo --surfel --show-surfels --surfel-debug-cells
```

直接从盒子背面观察室内/室外防漏光测试：

```bash
./build/CornellProbeDemo --outside-view --show-probes
```

要求 macOS 13+ 和 Xcode Command Line Tools。首次启动会执行 probe 烘焙和
MLP 训练，在 Apple Silicon 上通常需要数秒到数十秒。

## 操作

| 按键/输入 | 功能 |
|---|---|
| `1` | Naive trilinear probe sampling |
| `2` | 解析烘焙 Offset texture |
| `3` | MLP 解压 Offset texture |
| `D` | DDGI octahedral depth + Chebyshev visibility |
| `S` | EA/DICE GIBS 风格 Surfel GI |
| `4` | Progressive Path Tracing Ground Truth |
| `P` | 显示/隐藏 probes |
| `F` | 显示/隐藏 Surfel irradiance cache |
| `O` | 前方室内 / 背墙室外视角切换 |
| 鼠标左键拖动 | 环绕相机 |
| 滚轮 | 缩放 |

左上角 UI 提供同样的控制：

- `Renderer`：Realtime Probe GI / Path Tracing Ground Truth
- `Front interior / Back exterior`：直接切换盒内和背墙外测试视角
- `Anti-leak reconstruction`：独立开关防漏光重建
- `Offset / MLP / DDGI / Surfel`：选择实时 GI 重建方式
- `Show probe positions`：显示实例化 UV Sphere probe debug mesh
- `Show Surfel cache`：用小球显示当前视角生成的 Surfel 位置和 irradiance
- `Probe sphere radius`：实时调整 debug 球的世界空间半径
- `Reset path-trace accumulation`：清空当前相机的 Ground Truth 累积

移动相机或改变窗口尺寸时，Path Tracing 会自动重新开始累积。也可以用
`./build/CornellProbeDemo --ground-truth` 直接从 Ground Truth 模式启动。
`--outside-view` 会把相机放到背墙外侧；可与 `--show-probes`、
`--ground-truth` 组合使用。

室外主光当前默认关闭，避免干扰基础 Offset 对比。需要强光漏光压力测试时运行
`./build/CornellProbeDemo --outdoor-light --outside-view --show-probes`。开启后它会
同时进入 CPU Probe path-trace 烘焙与 Metal Ground Truth：背墙外表面和墙外
Probe 接收主光，而封闭背墙后的室内 Probe 不应直接见光。

当前 Probe 使用 **L1 SH**：每个 RGB 通道 4 个系数（1 个 L0 常数项和 3 个
L1 方向项），GPU 中对应 4 张 `RGBA16Float` 3D 纹理。Probe debug 使用
实例化 UV Sphere；球面每个片元以自身法线作为方向，直接求值该 Probe 的
L1 RGB radiance，因此能看到球谐的方向分布。盒外 Probe 同样执行完整的
path-trace 烘焙并显示实际 SH，只用青色 rim 标识位置；实体内部无效 Probe
显示为洋红色。墙体采用双面观察法线，绕到盒子外部时会实际采样墙外 Probe 层。

## DDGI 深度可见性

烘焙阶段为每个有效 Probe 的 12×12 八面体 texel 发射 4 条子像素方向射线，
记录命中距离的一阶矩 `E[d]` 和二阶矩 `E[d²]`，再对 moment pair 做一次 3×3
tent 预滤波。GPU 数据使用一张 `RG16Float texture2d_array`，512 个 Probe 共
约 288.0 KiB；实体内部无效 Probe 的 slice 清零。

运行时不先混合深度。着色点分别查询 cell 的 8 个 Probe：将
`probe → shading point` 方向编码到八面体 UV，读取两个深度矩，用方差和
Chebyshev 上界估算可见性，再乘 trilinear 与 wrap-normal 权重混合各自的 SH
irradiance。这能压低墙另一侧 Probe 的权重，并保留同侧 Probe 的归一化亮度。
当前实现是静态烘焙验证版；动态 DDGI 可在相同存储布局上改为分帧更新 rays。

## EA/DICE GIBS 风格 Surfel GI

实现依据 EA SEED 在 SIGGRAPH 2021 公开的 GIBS 数据流：从 GBuffer 的屏幕
tile 找覆盖缺口生成 world-space Surfel；Surfel 插入 uniform-grid
acceleration cells；像素重建世界位置后查询 cell 的前 N 个 Surfel，并按距离和
法线重建 irradiance；低覆盖权重由 cell average 补齐；射线命中点还会查询上一帧
Surfel lighting，使间接光在多帧中传播。

本 Demo 的具体落地：

- 最大 8192 个 Surfel，单个 64 bytes；16³ cells，每 cell 最多 64 个引用
- 每轮先生成一张 `R16F` coverage texture；每个 16×16 tile 以随机顺序遍历
  texel、选择覆盖最低的有效 GBuffer 样本，再通过随机阈值决定是否生成
- gap filling 跨 16 帧迭代，因此 Surfel 位置和半径呈随机分布，而不是 tile 中心网格；
  半径由选中 texel 的世界空间偏导自适应计算，且严格小于 cell 边长
- Surfel 在当前静止视角下跨帧持久、参与后续 coverage 并累积光照；移动相机或改变窗口尺寸会重建缓存，
  便于这个小 Demo 避免视角采样重复与生命周期管理掩盖算法对比
- 一个 Surfel 会登记到自身圆盘触及的相邻 cells，避免 cell 边界断层
- cell 是固定世界空间网格：`min=(-1.28,-0.28,-1.28)`、边长 `0.16`、
  `16×16×16`；索引为 `x + 16×(y + 16×z)`，每格保存 count 与最多 64 个
  Surfel indices
- 每帧约 `surfelCount × 8` 条射线；Cornell 场景用 Metal compute 软件三角形求交，
  便于在不依赖特定 GPU RT feature 的机器上运行
- trace 后进行两次 ping-pong、variance-adaptive 同 cell irradiance sharing；最终像素使用 radial、
  normal 与 plane-depth 权重，并以 cell average 填充局部核未覆盖的余量
- apply 阶段按 coverage 空间合成：局部权重小于 1 时使用
  `localSum + cellAverage × (1-coverage)`，大于 1 时只归一化 localSum；不能把
  cell average 当作当前 cell 的主要输出，否则世界空间网格会直接显示成方块
- 首帧的历史缓存为空，着色器会拒绝零法线/零样本/非有限数据，避免
  `normalize(0)` 产生 NaN 并污染 temporal accumulation
- 当前固定缓存约 2.02 MiB，不含三张临时 GBuffer 与 depth；UI 显示实际
  Surfel 数量、每帧 rays 和缓存大小

这是一版可读、可比较的原理验证，不是 EA 内部实现的逐行复刻。公开演讲里的
4×4 radial depth function 在这里简化成法线一致性与指数 plane-depth rejection；
生产版还应加入 Surfel 生命周期/逐帧预算、动态几何失效、压缩 cell lists，以及
Metal intersection functions 或硬件 RT acceleration structure。对于 TBDR 手游，
应优先复用引擎已有 GBuffer，并把 spawn/trace/filter 分帧调度，避免本 Demo 为
forward renderer 单独建立 GBuffer 的瞬时带宽与内存成本。

技术来源：

- [EA SEED: Dynamic Diffuse Global Illumination with Ray-Traced Irradiance Fields](https://www.ea.com/seed/amp/news/siggraph21-global-illumination-surfels)
- [SIGGRAPH 2021 GIBS presentation PDF](https://media.contentapi.ea.com/content/dam/ea/seed/presentations/seed-siggraph21-surfel-gi.pdf)

## 运行时采样链

```text
Naive:
    4 × SH texture trilinear samples

Offset / MLP:
    1 × RGBA8Snorm offset trilinear sample
              ↓ dependent coordinate
    4 × SH texture trilinear samples

DDGI:
    8 probes × 1 RG16F oct-depth bilinear sample
              + Chebyshev / wrap-normal weights
    8 probes × 4 SH coefficient samples
              + normalized weighted blend

Surfel GI:
    camera change: GBuffer + reset persistent surfel cache
    first 16 frames: screen coverage
              + stochastic lowest-coverage texel spawn
              + world-cell insertion
    every frame: surfelCount × 8 scene rays + cell irradiance sharing
    every shaded pixel: current-cell list traversal
              + radial / normal / plane-depth filtering
              + cell-average remainder
```

窗口标题会显示当前模式、Offset 活跃 texel 比例、MLP RMSE、原始 Offset
纹理、MLP 参数、DDGI depth moments 和 Surfel cache 大小、Path Tracing spp
与 GPU 时间。这里使用 dense atlas 方便准确比较；手游版本应进一步改成
“墙边 active cell 稀疏 brick + 普通 cell bypass”。Ground Truth 与当前
Cornell 软件 triangle trace 都是验证路径，不代表大型移动场景的最终预算。
