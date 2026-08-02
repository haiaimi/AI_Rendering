# PC Build Demo — Metal PBR 装机渲染器

独立 Metal 程序，直接调用 Metal API，展示 PC 装机场景的多材质 PBR 渲染。

## 特性

- **独立 Metal 程序**：Swift + Metal Shading Language，无第三方引擎依赖
- **多组件独立材质**：主板、CPU、显卡、内存、电源、机箱、SSD、散热器等各有 PBR 材质
- **混合渲染管线**：不透明延迟渲染 + Forward Transparent Glass
- **GTAO**：Horizon GTAO 输出 Bent Normal，驱动方向性天光遮蔽
- **SSGI**：轻量单次屏幕空间漫反射颜色反弹
- **SSR**：屏幕空间反射，增强金属表面高光
- **光追可选**：基于 Metal Ray Tracing API 的反射与 AO（按 `T` 切换，需 Apple Silicon 或支持光追的 GPU）

## 装机动画

启动后自动播放约 14 秒装机流程，循环播放：

1. 展示空机箱
2. 主板从侧面滑入安装
3. CPU 垂直压入插座
4. 散热器扣上
5. 内存条 ×2 依次插入
6. 显卡从前方推入 PCIe 槽
7. NVMe SSD 滑入 M.2 槽

| 按键 | 功能 |
|------|------|
| **空格** | 重新播放动画 |
| **P** | 暂停 / 继续 |
| 鼠标拖拽 | 手动旋转（恢复自动环绕：空格重置） |

## 构建

```bash
cd pc_build_demo
chmod +x build.sh
./build.sh
```

## 运行

```bash
./build/PCBuildDemo
```

> metallib 需与可执行文件同目录，`build.sh` 会自动输出到 `build/` 目录。

## 操作

| 按键 | 功能 |
|------|------|
| 鼠标拖拽 | 旋转视角 |
| 滚轮 | 缩放 |
| Tab / [ / ] | 切换选中组件 |
| G | 开关 GTAO |
| I | 开关 SSGI 间接漫反射 |
| R | 开关 SSR |
| T | 开关光追 |
| S | 开关太阳阴影 |
| D | 循环切换 Shadow Map 调试视图 |

## 渲染管线

```
Geometry Pass (G-Buffer)
    ├── Albedo + Metallic
    ├── Normal + Roughness
    └── Emissive + AO
         ↓
Horizon GTAO (AO + Bent Normal, bilateral blur)
         ↓
PBR Lighting (Cook-Torrance + analytic sky)
         ↓
[Optional] Ray Tracing Reflections
         ↓
SSR Pass
         ↓
SSGI Diffuse Bounce
         ↓
Forward Transparent Glass
         ↓
Tone Mapping + Present
```

## 系统要求

- macOS 13+ (Ventura)
- Xcode Command Line Tools
- 光追：Apple M 系列芯片或 AMD Radeon Pro 5000 系列及以上

## 项目结构

```
pc_build_demo/
├── build.sh
├── Shaders/          # Metal 着色器
│   ├── Common.h
│   ├── GBuffer.metal
│   ├── Lighting.metal
│   ├── GTAO.metal
│   ├── SSGI.metal
│   ├── GlassForward.metal
│   ├── SSR.metal
│   ├── RayTrace.metal
│   ├── PostProcess.metal
│   └── Fullscreen.metal
└── Sources/
    ├── main.swift
    ├── AppDelegate.swift
    ├── MetalView.swift
    └── Renderer/
        ├── MetalRenderer.swift
        ├── PCScene.swift
        ├── Material.swift
        ├── Mesh.swift
        ├── Camera.swift
        └── Math.swift
```
