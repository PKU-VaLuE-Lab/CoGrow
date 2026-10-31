#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BEAT_ROOT=$(cd "$REPO_ROOT/../../.." && pwd)
export PYTHON_BIN="${BEAT_MINECRAFT_PYTHON:-python}"
export MINESTUDIO_DIR="${BEAT_MINECRAFT_RUNTIME:-$BEAT_ROOT/assets/minecraft_runtime}"
export BEAT_MINECRAFT_JAR="${BEAT_MINECRAFT_JAR:-$MINESTUDIO_DIR/engine/build/libs/mcprec-6.13.jar}"
export BEAT_STEVE_MODEL="${BEAT_STEVE_MODEL:-$BEAT_ROOT/assets/models/steve1}"
export PYTHONPATH="$REPO_ROOT:${BEAT_MINESTUDIO_SOURCE:-$BEAT_ROOT/third_party/MineStudio}:${PYTHONPATH:-}"
export PATH="$HOME/.local/bin:$PATH"
if [[ -n ${JAVA_HOME:-} ]]; then export PATH="$JAVA_HOME/bin:$PATH"; fi
export CUDA_VISIBLE_DEVICES="${BEAT_MINECRAFT_GPUS:-0,7}"
# Minecraft's local RPC must not be routed through an HTTP proxy. The planner
# receives its explicit --proxy option independently.
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export MINECRAFT_NATIVE_DIR="$MINESTUDIO_DIR/native_libraries"
export MINESTUDIO_MAX_RESETTING_ENV_COUNT=4 MINESTUDIO_MAX_MEM=4G
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MALLOC_ARENA_MAX=2
export LP_NUM_THREADS=2 DISPLAY=:99
export JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=2 -XX:ParallelGCThreads=1 -XX:ConcGCThreads=1 -Dorg.lwjgl.system.SharedLibraryExtractPath=$MINECRAFT_NATIVE_DIR -XX:ErrorFile=$MINESTUDIO_DIR/jvm_error_%p.log"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$REPO_ROOT"
if [[ " $* " != *" --compile-only "* ]]; then
  "$PYTHON_BIN" -m Minecraft.cleanup_stale_resets
  "$PYTHON_BIN" - <<'PY'
import os
from pathlib import Path
from zipfile import ZipFile
directory = Path(os.environ['MINECRAFT_NATIVE_DIR'])
directory.mkdir(parents=True, exist_ok=True)
with ZipFile(os.environ['BEAT_MINECRAFT_JAR']) as jar:
    for name in jar.namelist():
        if '/' not in name and name.endswith('.so') and not (directory / name).exists():
            (directory / name).write_bytes(jar.read(name))
            (directory / name).chmod(0o444)
PY
fi
exec "$PYTHON_BIN" -u -m Minecraft.recent_baselines \
  --workers 16 --actor-count 2 --actor-device cuda:0,cuda:1 \
  --steve "$BEAT_STEVE_MODEL" --jar "$BEAT_MINECRAFT_JAR" --port-base 62000 "$@"
