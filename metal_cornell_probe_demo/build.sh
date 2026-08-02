#!/bin/bash
set -euo pipefail

DEMO_ROOT="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="$DEMO_ROOT/build"

mkdir -p "$BUILD_DIR"

echo "==> Compiling Metal shader"
xcrun -sdk macosx metal -c \
  "$DEMO_ROOT/Shaders/Cornell.metal" \
  -o "$BUILD_DIR/Cornell.air"
xcrun -sdk macosx metallib \
  "$BUILD_DIR/Cornell.air" \
  -o "$BUILD_DIR/default.metallib"

echo "==> Compiling Swift"
swiftc -O \
  "$DEMO_ROOT/Sources/main.swift" \
  "$DEMO_ROOT/Sources/App.swift" \
  "$DEMO_ROOT/Sources/Scene.swift" \
  "$DEMO_ROOT/Sources/ProbeBaker.swift" \
  "$DEMO_ROOT/Sources/TinyMLP.swift" \
  "$DEMO_ROOT/Sources/SurfelGI.swift" \
  "$DEMO_ROOT/Sources/Renderer.swift" \
  -o "$BUILD_DIR/CornellProbeDemo" \
  -framework Metal \
  -framework MetalKit \
  -framework AppKit \
  -framework QuartzCore

echo "==> Done: $BUILD_DIR/CornellProbeDemo"
echo "    Run: cd $DEMO_ROOT && ./build/CornellProbeDemo"
