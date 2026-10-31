#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BEAT_ROOT=$(cd "$REPO_ROOT/../../.." && pwd)
OUTPUT="$BEAT_ROOT/runs/minecraft_october/recent_baselines_20261029"
args=("$@")
for ((i=0; i<${#args[@]}; i++)); do
  if [[ ${args[i]} == --output ]]; then OUTPUT=${args[i+1]}; fi
  if [[ ${args[i]} == --output=* ]]; then OUTPUT=${args[i]#--output=}; fi
done
mkdir -p "$OUTPUT"
# The unit retains every detached Java/Xvfb child and kills the entire group
# on failure; the Python subreaper waits for orphaned children as they exit.
environment=()
for name in BEAT_MINECRAFT_PYTHON BEAT_MINECRAFT_RUNTIME BEAT_MINECRAFT_JAR BEAT_STEVE_MODEL BEAT_MINESTUDIO_SOURCE BEAT_MINECRAFT_GPUS JAVA_HOME; do
  if [[ -n ${!name:-} ]]; then environment+=(--setenv="$name=${!name}"); fi
done
exec systemd-run --user --collect --unit=beat-minecraft-october "${environment[@]}" \
  --property=KillMode=control-group --property=TimeoutStopSec=45 \
  --property=Restart=no \
  --property="StandardOutput=append:$OUTPUT/launcher.log" \
  --property=StandardError=inherit --working-directory="$REPO_ROOT" \
  /usr/bin/python3 -u Minecraft/supervise_recent_baselines.py --output "$OUTPUT" "$@"
