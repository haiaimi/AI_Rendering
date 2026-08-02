#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
BUILD="$ROOT/build"
SHADERS="$ROOT/Shaders"
SRC="$ROOT/Sources"

mkdir -p "$BUILD"

echo "==> Compiling Metal shaders..."
METAL_SOURCES=(
  GBuffer Lighting GTAO SSR PostProcess RayTrace Fullscreen Shadow ShadowDebug TAA GlassForward SSGI
)
AIR_FILES=()
for name in "${METAL_SOURCES[@]}"; do
  xcrun -sdk macosx metal -c "$SHADERS/$name.metal" -o "$BUILD/$name.air" \
    -I "$SHADERS"
  AIR_FILES+=("$BUILD/$name.air")
done
xcrun -sdk macosx metallib "${AIR_FILES[@]}" -o "$BUILD/default.metallib"

echo "==> Compiling Swift..."
swiftc -O \
  "$SRC/main.swift" \
  "$SRC/AppDelegate.swift" \
  "$SRC/MetalView.swift" \
  "$SRC/Renderer/Math.swift" \
  "$SRC/Renderer/Camera.swift" \
  "$SRC/Renderer/Material.swift" \
  "$SRC/Renderer/Mesh.swift" \
  "$SRC/Renderer/MeshBuilder.swift" \
  "$SRC/Renderer/PCModels.swift" \
  "$SRC/Renderer/BuildAnimation.swift" \
  "$SRC/Renderer/PCScene.swift" \
  "$SRC/Renderer/ProceduralTextures.swift" \
  "$SRC/Renderer/MetalFXUpscaler.swift" \
  "$SRC/Renderer/MetalRenderer.swift" \
  -o "$BUILD/PCBuildDemo" \
  -framework Metal \
  -framework MetalKit \
  -framework MetalFX \
  -framework AppKit \
  -framework QuartzCore \
  -framework Cocoa

echo "==> Done: $BUILD/PCBuildDemo"
echo "    Run: cd $ROOT && ./build/PCBuildDemo"
