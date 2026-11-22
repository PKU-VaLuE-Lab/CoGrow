"""Per-episode metadata and video artifacts."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from ..runtime.episode import extract_frame


def info_snapshot(info: Mapping[str, Any]) -> Dict[str, Any]:
    def pick(*keys: str) -> Dict[str, Any]:
        for key in keys:
            value = info.get(key)
            if isinstance(value, Mapping):
                return dict(value)
        return {}

    position = pick("location_stats", "location", "position", "pos") or {
        key: info[key]
        for key in ("xpos", "ypos", "zpos", "x", "y", "z", "yaw", "pitch")
        if info.get(key) is not None
    }
    runtime = pick("runtime_debug_info")
    debug_keys = (
        "voxel_feature_updated",
        "voxel_feature_source",
        "voxel_feature_age",
        "raycast_block",
        "visible_target_block",
        "local_target_block",
        "target_distance",
        "target_angle_error",
    )
    return {
        "inventory": pick("inventory", "inventory_items"),
        "equipped_items": pick("equipped_items"),
        "mobs": info.get("mobs", []),
        "mob_coordinate_frame": (
            "world_spawn_estimate"
            if any(
                isinstance(mob, Mapping) and mob.get("source") == "summon_position_before_fall"
                for mob in (info.get("mobs") or [])
            )
            else "relative_to_player"
        ),
        "position": position,
        "view": {key: info[key] for key in ("yaw", "pitch", "compassAngle") if info.get(key) is not None},
        "events": {key: runtime[key] for key in debug_keys if key in runtime},
        "health": info.get("health"),
        "food_level": info.get("food_level"),
        "done": bool(info.get("done", False)),
        "failure_reason": info.get("failure_reason"),
    }


def episode_dir(payload: Mapping[str, Any], label: str, seed: int, index: int) -> Optional[Path]:
    enabled = any(
        bool(payload[key])
        for key in (
            "save_episode_artifacts",
            "save_video",
            "save_phase_checkpoints",
        )
    )
    output_dir = str(payload["output_dir"]).strip()
    if not enabled or not output_dir:
        return None
    return Path(output_dir) / "episodes" / f"episode_{index:06d}_seed_{seed}_{label}"


def start_video(payload: Mapping[str, Any], directory: Optional[Path]) -> Optional[Dict[str, Any]]:
    if directory is None or not bool(payload["save_video"]):
        return None
    return {
        "path": directory / "episode.mp4",
        "process": None,
        "frame_shape": None,
        "frame_count": 0,
        "error": None,
        "captured_steps": set(),
        "frame_interval": int(payload["video_frame_interval"]),
        "fps": float(payload["video_fps"]),
        "max_frames": int(payload["video_max_frames"]),
    }


def finish_video(video: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if video is None:
        return {
            "video": None,
            "video_error": None,
            "video_frame_count": 0,
        }
    process = video.get("process")
    if process is not None:
        if process.stdin is not None:
            process.stdin.close()
        stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
        return_code = process.wait()
        subprocess.CompletedProcess([], return_code, stderr=stderr).check_returncode()
    path = Path(video["path"])
    frame_count = int(video["frame_count"])
    return {
        "video": str(path),
        "video_error": None,
        "video_frame_count": frame_count,
    }


def _render_overlay(
    frame: np.ndarray,
    step: int,
    phase: str,
    reward: Optional[float],
    score: Optional[float],
    logs: Optional[int],
) -> np.ndarray:
    from PIL import Image, ImageDraw

    image = Image.fromarray(frame).convert("RGB")
    draw = ImageDraw.Draw(image, "RGBA")
    lines = [f"step={step}", f"phase={phase}"]
    if reward is not None:
        lines.append(f"reward={reward:.4g}")
    if score is not None:
        lines.append(f"score={score:.4g}")
    if logs is not None:
        lines.append(f"logs={logs}")
    width = max(180, min(image.width, 12 + max(map(len, lines)) * 7))
    draw.rectangle((0, 0, width, 8 + len(lines) * 14), fill=(0, 0, 0, 150))
    for index, line in enumerate(lines):
        draw.text((6, 4 + index * 14), line, fill=(255, 255, 255, 255))
    return np.asarray(image, dtype=np.uint8)


def _write_video_frame(video: Dict[str, Any], frame: np.ndarray) -> None:
    array = np.ascontiguousarray(np.asarray(frame, dtype=np.uint8))
    process = video.get("process")
    if process is None:
        path = Path(video["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        height, width = array.shape[:2]
        process = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", f"{video['fps']:g}",
                "-i", "-", "-an", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-vcodec", "libx264", "-preset", "veryfast", "-crf", "23",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        video.update({"process": process, "frame_shape": (height, width)})
    process.stdin.write(array.tobytes())
    video["frame_count"] += 1


def capture_video_frame(
    video: Optional[Dict[str, Any]],
    obs: Any,
    step: int,
    *,
    phase: str,
    reward: Optional[float] = None,
    score: Optional[float] = None,
    logs: Optional[int] = None,
    force: bool = False,
) -> None:
    if video is None or video.get("error"):
        return
    if not force and step % video["frame_interval"]:
        return
    captured = video["captured_steps"]
    if step in captured or (video["max_frames"] and video["frame_count"] >= video["max_frames"]):
        return
    frame = extract_frame(obs)
    if frame is None:
        return
    _write_video_frame(video, _render_overlay(frame, step, phase, reward, score, logs))
    captured.add(step)


def write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(data), indent=2, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), sort_keys=True) + "\n")


def finalize(
    payload: Mapping[str, Any],
    result: Dict[str, Any],
    directory: Optional[Path],
    action_rows: Sequence[Mapping[str, Any]],
    raw_action_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    if directory is None or not bool(payload["save_episode_artifacts"]):
        return result
    action_path = directory / "action.jsonl"
    raw_action_path = directory / "raw_action.jsonl"
    metadata_path = directory / "metadata.json"
    _write_jsonl(action_path, action_rows)
    _write_jsonl(raw_action_path, raw_action_rows)
    result.update(
        artifact_dir=str(directory),
        action_path=str(action_path),
        raw_action_path=str(raw_action_path),
        metadata_path=str(metadata_path),
    )
    write_json(metadata_path, result)
    write_json(
        directory / ("success.json" if result["success"] else "loss.json"),
        {
            "success": bool(result["success"]),
            "task_name": result["task_name"],
            "rollout_kind": result["rollout_kind"],
            "seed": int(result["seed"]),
            "episode_index": int(result["episode_index"]),
            "steps": int(result["steps"]),
            "failure_reason": result["failure_reason"],
            "metadata": str(metadata_path),
        },
    )
    return result
