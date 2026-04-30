#!/usr/bin/env bash
set -euo pipefail

# build.sh — compile src/ffi/shim.c into lib/llama_shim.dylib
# Supports: vendor/llama.cpp (cmake), or brew-installed llama.cpp

ROOT="$(cd "$(dirname "$0")" && pwd)"
SHIM_SRC="$ROOT/src/ffi/shim.c"
OUT_DIR="$ROOT/lib"
OUT_LIB="$OUT_DIR/llama_shim.dylib"
JOBS="${JOBS:-$(sysctl -n hw.logicalcpu 2>/dev/null || nproc)}"

mkdir -p "$OUT_DIR"

LLAMA_INCLUDE=""
LLAMA_LIB_DIR=""

# ── 1. vendor/llama.cpp ───────────────────────────────────────────────────────

if [ -d "$ROOT/vendor/llama.cpp" ]; then
  VENDOR="$ROOT/vendor/llama.cpp"
  BUILD="$VENDOR/build"
  echo "[build] Found vendor/llama.cpp"

  # Locate header
  if [ -f "$VENDOR/include/llama.h" ]; then
    LLAMA_INCLUDE="$VENDOR/include"
  elif [ -f "$VENDOR/llama.h" ]; then
    LLAMA_INCLUDE="$VENDOR"
  else
    echo "[build] ERROR: llama.h not found in vendor/llama.cpp"
    exit 1
  fi

  # cmake outputs dylibs to build/bin/ in recent llama.cpp versions
  for candidate in "$BUILD/bin" "$BUILD/src" "$BUILD"; do
    if [ -f "$candidate/libllama.dylib" ]; then
      LLAMA_LIB_DIR="$candidate"
      break
    fi
  done

  # If not built yet, run cmake now
  if [ -z "$LLAMA_LIB_DIR" ]; then
    echo "[build] Running cmake + build (-j$JOBS)…"
    cmake -S "$VENDOR" -B "$BUILD" \
      -DCMAKE_BUILD_TYPE=Release \
      -DLLAMA_METAL=ON \
      -DBUILD_SHARED_LIBS=ON
    cmake --build "$BUILD" --target llama -j "$JOBS"

    for candidate in "$BUILD/bin" "$BUILD/src" "$BUILD"; do
      if [ -f "$candidate/libllama.dylib" ]; then
        LLAMA_LIB_DIR="$candidate"
        break
      fi
    done
  else
    echo "[build] vendor/llama.cpp already built — skipping cmake"
  fi

  if [ -z "$LLAMA_LIB_DIR" ]; then
    echo "[build] ERROR: libllama.dylib not found anywhere under $BUILD"
    exit 1
  fi
fi

# ── 2. Homebrew fallback ──────────────────────────────────────────────────────

if [ -z "$LLAMA_INCLUDE" ]; then
  for prefix in /opt/homebrew /usr/local; do
    if [ -f "$prefix/include/llama.h" ] && [ -f "$prefix/lib/libllama.dylib" ]; then
      echo "[build] Using Homebrew llama.cpp at $prefix"
      LLAMA_INCLUDE="$prefix/include"
      LLAMA_LIB_DIR="$prefix/lib"
      break
    fi
  done
fi

# ── Validate ──────────────────────────────────────────────────────────────────

if [ -z "$LLAMA_INCLUDE" ] || [ -z "$LLAMA_LIB_DIR" ]; then
  echo ""
  echo "[build] ERROR: llama.cpp not found."
  echo ""
  echo "Option A — vendor submodule (recommended):"
  echo "  git submodule add https://github.com/ggerganov/llama.cpp vendor/llama.cpp"
  echo "  ./build.sh"
  echo ""
  echo "Option B — Homebrew:"
  echo "  brew install cmake llama.cpp"
  echo "  ./build.sh"
  echo ""
  exit 1
fi

echo "[build] Headers   : $LLAMA_INCLUDE"
echo "[build] Dylib dir : $LLAMA_LIB_DIR"
echo "[build] Output    : $OUT_LIB"

# ── Compile shim ──────────────────────────────────────────────────────────────

# @loader_path is the directory containing llama_shim.dylib (i.e. lib/).
# The rpath points from there to the llama.cpp dylib directory so the OS
# can find libllama.dylib (and its siblings) at runtime without install_name_tool.
RPATH="@loader_path/../vendor/llama.cpp/build/bin"

clang \
  -std=c11 -O2 -fPIC -dynamiclib \
  -I"$LLAMA_INCLUDE" \
  -I"$LLAMA_INCLUDE/../ggml/include" \
  -L"$LLAMA_LIB_DIR" -lllama \
  -Wl,-rpath,"$RPATH" \
  -framework Metal -framework Foundation -framework Accelerate \
  "$SHIM_SRC" \
  -o "$OUT_LIB"

echo "[build] Done → $OUT_LIB"
