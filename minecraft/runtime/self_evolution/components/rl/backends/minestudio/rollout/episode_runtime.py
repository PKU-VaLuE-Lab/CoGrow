"""Shared MineStudio policy, process and episode runtime."""

from __future__ import annotations

import argparse
import atexit
import json
import math
import multiprocessing as mp
import os
import queue
import random
import signal
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing.connection import Client, Listener
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from ..benchmarks import (
    initialize_benchmark_episode,
    merge_benchmark_info,
)
from ..model.policy_backend import (
    apply_action_profiles,
    batch_policy_observation,
    compact_action_profile_logits,
    forward_policy,
    initial_policy_state,
    load_policy,
    merge_policy_observations,
    observation_policy_condition,
    observation_action_profile,
    sample_rollout_policy_condition,
)
from ..model.vpt_actor import load_vpt_state_from_checkpoint
from ..runtime.episode import (
    CAMERA_NULL,
    limit_torch_cpu_threads,
    runtime_args,
)
from ..runtime.core import (
    build_episode_context,
    create_environment,
    load_checkpoint,
    merge_environment_info,
    prepare_vpt_observation,
    save_checkpoint,
)
from ..vpt_state import load_vpt_recurrent_state, save_vpt_recurrent_state


_WORKER_VPT_CACHE: Dict[Tuple[str, str, str, str, str], Any] = {}
_WORKER_VPT_UPDATE_CACHE: Dict[Tuple[int, str], Tuple[str, int, int]] = {}
_CENTRAL_VPT_ADDRESSES: List[str] = []
_CENTRAL_VPT_CONNECTIONS: Dict[int, Any] = {}
_CENTRAL_VPT_CHECKPOINT_ACTORS: Dict[str, Tuple[int, ...]] = {}
_WORKER_PERSISTENT_ENV: Optional[Tuple[Any, argparse.Namespace, str]] = None
_WORKER_START_STAGGERED = False


def stage_file_for_workers(path: str | Path, args: argparse.Namespace) -> str:
    cache_dir = str(args.local_cache_dir)
    if cache_dir.lower() in {"none", "off", "false"}:
        return str(path)
    source = Path(path)
    stat = source.stat()
    target = Path(cache_dir) / f"{source.name}.{stat.st_size}.{int(stat.st_mtime)}"
    if target.exists() and target.stat().st_size == stat.st_size:
        return str(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp.{os.getpid()}")
    shutil.copy2(source, tmp)
    os.replace(tmp, target)
    return str(target)


def _load_vpt(
    device: str,
    model_path: Optional[str],
    weights_path: Optional[str],
    policy_backend: str = "vpt",
    steve1_model_path: Optional[str] = None,
) -> Any:
    if device == "auto":
        device = "cuda"
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.set_device(torch.device(device))
    return load_policy(
        str(policy_backend),
        device=str(device),
        vpt_model_path=model_path,
        vpt_weights_path=weights_path,
        steve1_model_path=steve1_model_path,
        frozen=True,
    )


def cached_vpt(
    device: str,
    model_path: Optional[str],
    weights_path: Optional[str],
    policy_backend: str = "vpt",
    steve1_model_path: Optional[str] = None,
) -> Any:
    backend = str(policy_backend)
    key = (str(device), backend, str(model_path or ""), str(weights_path or ""), str(steve1_model_path or ""))
    policy = _WORKER_VPT_CACHE.get(key)
    if policy is None:
        policy = _load_vpt(device, model_path, weights_path, backend, steve1_model_path)
        _WORKER_VPT_CACHE[key] = policy
    return policy


def apply_checkpoint_vpt_state(vpt_policy: Any, path: str | Path) -> None:
    source = Path(path)
    stat = source.stat()
    key = (id(vpt_policy), str(vpt_policy.device))
    update_key = (str(source), int(stat.st_size), int(stat.st_mtime_ns))
    if _WORKER_VPT_UPDATE_CACHE.get(key) == update_key:
        return
    load_vpt_state_from_checkpoint(vpt_policy, source, device=str(vpt_policy.device))
    _WORKER_VPT_UPDATE_CACHE[key] = update_key


def configure_rollout_cuda(device: str) -> None:
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return
    cuda_device = torch.device(device)
    torch.cuda.set_device(cuda_device)


def _vpt_forward_latent(
    vpt_policy: Any,
    obs: Any,
    state_in: Optional[List[torch.Tensor]],
    head_index: int = 0,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor], List[torch.Tensor], Dict[str, Any], torch.Tensor]:
    input_bt = batch_policy_observation(
        vpt_policy,
        prepare_vpt_observation(obs),
    )
    output = forward_policy(
        vpt_policy,
        input_bt,
        state_in,
        head_indices=torch.as_tensor([head_index], device=vpt_policy.device),
    )
    return (
        output.pi_latent,
        output.value_latent,
        output.logits,
        output.base_logits,
        output.state_out,
        input_bt,
        output.value_norm,
    )


def _tensor_scalar(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return int(value.detach().cpu().reshape(-1)[0].item())
    if isinstance(value, np.ndarray):
        return int(value.reshape(-1)[0].item())
    if isinstance(value, (list, tuple)):
        return _tensor_scalar(value[0]) if value else 0
    return int(value)


def _env_action_from_sample(action: Mapping[str, Any]) -> Dict[str, int]:
    return {
        "buttons": _tensor_scalar(action.get("buttons", 0)),
        "camera": _tensor_scalar(action.get("camera", CAMERA_NULL)),
    }


def _sample_policy_actions(
    pi_head: Any,
    logits: Mapping[str, torch.Tensor],
    *,
    deterministic: bool,
    sampling_seeds: Optional[Sequence[int]] = None,
) -> Dict[str, torch.Tensor]:
    """Keep stochastic paired-evaluation draws independent of actor batching."""
    if sampling_seeds is None:
        return pi_head.sample(logits, deterministic=deterministic)
    device = logits["buttons"].device
    samples = []
    for index, seed in enumerate(sampling_seeds):
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(int(seed))
            else:
                torch.manual_seed(int(seed))
            samples.append(pi_head.sample(
                {key: value[index : index + 1] for key, value in logits.items()},
                deterministic=deterministic,
            ))
    return {key: torch.cat([sample[key] for sample in samples], dim=0) for key in samples[0]}


def sample_with_policy(
    vpt_policy: Any,
    obs: Any,
    aux: np.ndarray,
    state_in: Optional[List[torch.Tensor]],
    deterministic: bool,
    collect_vpt_input: bool = False,
    predict_value: bool = False,
    task_index: int = 0,
    head_index: Optional[int] = None,
    policy_sampling_seed: Optional[int] = None,
    policy_condition_sampling_seed: Optional[int] = None,
) -> Tuple[Dict[str, int], List[torch.Tensor], Dict[str, np.ndarray]]:
    head_index = task_index if head_index is None else int(head_index)
    condition = observation_policy_condition(obs)
    sampled_condition = None
    if condition is not None and not condition.get("prior_deterministic", True) and state_in is None:
        sampled_condition = _sample_rollout_condition(vpt_policy, condition, policy_condition_sampling_seed)
        obs = dict(obs, condition=sampled_condition)
    pi_h, value_h, policy_logits, base_logits, state_out, input_bt, value_norm = _vpt_forward_latent(
        vpt_policy,
        obs,
        state_in,
        head_index,
    )
    latent = pi_h[:, 0, :] if pi_h is not None else torch.zeros((1, 1), device=vpt_policy.device)
    logits = apply_action_profiles(
        {"buttons": policy_logits["buttons"][:, 0:1], "camera": policy_logits["camera"][:, 0:1]},
        observation_action_profile(obs),
    )
    frozen_logits = apply_action_profiles(
        {"buttons": base_logits["buttons"][:, 0:1], "camera": base_logits["camera"][:, 0:1]},
        observation_action_profile(obs),
    )
    action = _sample_policy_actions(
        vpt_policy.pi_head, logits, deterministic=deterministic,
        sampling_seeds=None if policy_sampling_seed is None else [policy_sampling_seed],
    )
    env_action = _env_action_from_sample(action)
    old_logprob = vpt_policy.pi_head.logprob(action, logits).reshape(-1)[0].detach()
    action_profile = observation_action_profile(obs)
    transition = {
        "latent": latent[0].detach().cpu().numpy().astype(np.float16),
        "value_latent": value_h[0, 0].detach().cpu().numpy().astype(np.float16),
        "aux": aux.astype(np.float32),
        "base_buttons": compact_action_profile_logits(
            frozen_logits["buttons"][0, 0], action_profile
        ).detach().cpu().numpy().astype(np.float16),
        "base_camera": frozen_logits["camera"][0, 0].detach().cpu().numpy().astype(np.float16),
        "old_buttons": compact_action_profile_logits(
            logits["buttons"][0, 0], action_profile
        ).detach().cpu().numpy().astype(np.float16),
        "old_camera": logits["camera"][0, 0].detach().cpu().numpy().astype(np.float16),
        "buttons": np.asarray([env_action["buttons"]], dtype=np.int64),
        "camera": np.asarray([env_action["camera"]], dtype=np.int64),
        "old_logprob": np.asarray(old_logprob.cpu().item(), dtype=np.float32),
        "task_index": int(task_index),
        "head_index": int(head_index),
    }
    if collect_vpt_input:
        transition["vpt_image"] = input_bt["image"][0, 0].detach().cpu().numpy().astype(np.uint8)
    if predict_value:
        value_step = value_norm[:, 0].reshape(-1)
        value = vpt_policy.value_head.denormalize(value_step.reshape(-1, 1)).reshape(-1)[0]
        transition["value_prediction"] = np.asarray(value.detach().cpu().item(), dtype=np.float32)
    if sampled_condition is not None:
        transition["policy_condition"] = sampled_condition
    return env_action, state_out, transition


def central_vpt_enabled(args_or_payload: Any) -> bool:
    if isinstance(args_or_payload, Mapping):
        return int(args_or_payload.get("rollout_vpt_actor_count", 0)) > 0
    return int(args_or_payload.rollout_vpt_actor_count) > 0


def _central_vpt_state_key(payload: Mapping[str, Any], episode_index: int, phase: str) -> str:
    return f"{payload.get('checkpoint')}:{int(episode_index)}:{phase}"


def _central_vpt_actor_index(
    episode_index: int,
    checkpoint: Optional[str] = None,
    checkpoint_actor_map: Optional[Mapping[str, Any]] = None,
) -> int:
    checkpoint_key = str(checkpoint or "")
    actor_indices: Optional[Sequence[int]] = None
    if checkpoint_actor_map is not None and checkpoint_key in checkpoint_actor_map:
        raw_indices = checkpoint_actor_map[checkpoint_key]
        actor_indices = (
            tuple(int(index) for index in raw_indices)
            if isinstance(raw_indices, Sequence) and not isinstance(raw_indices, (str, bytes))
            else (int(raw_indices),)
        )
    elif checkpoint_key in _CENTRAL_VPT_CHECKPOINT_ACTORS:
        actor_indices = _CENTRAL_VPT_CHECKPOINT_ACTORS[checkpoint_key]
    if actor_indices is not None:
        return int(actor_indices[int(episode_index) % len(actor_indices)])
    return int(episode_index) % len(_CENTRAL_VPT_ADDRESSES)


def _compact_vpt_observation(obs: Any) -> Any:
    prepared = prepare_vpt_observation(obs)
    if isinstance(prepared, Mapping) and prepared.get("image") is not None:
        compact: Dict[str, Any] = {"image": np.asarray(prepared["image"], dtype=np.uint8)}
        condition = observation_policy_condition(prepared)
        if condition is not None:
            compact["condition"] = dict(condition)
        action_profile = observation_action_profile(prepared)
        if action_profile:
            compact["action_profile"] = action_profile
        return compact
    return prepared


def _close_central_vpt_connections() -> None:
    for conn in list(_CENTRAL_VPT_CONNECTIONS.values()):
        conn.close()
    _CENTRAL_VPT_CONNECTIONS.clear()


def _init_central_vpt_client(addresses: Sequence[str], checkpoint_actor_map: Optional[Mapping[str, Any]] = None) -> None:
    global _CENTRAL_VPT_ADDRESSES, _CENTRAL_VPT_CHECKPOINT_ACTORS
    _CENTRAL_VPT_ADDRESSES = [str(address) for address in addresses]
    normalized: Dict[str, Tuple[int, ...]] = {}
    for checkpoint, value in dict(checkpoint_actor_map or {}).items():
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            indices = tuple(int(index) for index in value)
        else:
            indices = (int(value),)
        normalized[str(checkpoint)] = indices
    _CENTRAL_VPT_CHECKPOINT_ACTORS = normalized
    _close_central_vpt_connections()
    atexit.register(_close_central_vpt_connections)


def _central_vpt_connection(actor_index: int) -> Any:
    actor_index = int(actor_index)
    conn = _CENTRAL_VPT_CONNECTIONS.get(actor_index)
    if conn is not None:
        return conn
    conn = Client(_CENTRAL_VPT_ADDRESSES[actor_index], family="AF_UNIX")
    _CENTRAL_VPT_CONNECTIONS[actor_index] = conn
    return conn


def _central_vpt_rpc(actor_index: int, request: Mapping[str, Any]) -> Dict[str, Any]:
    conn = _central_vpt_connection(actor_index)
    conn.send(dict(request))
    response = conn.recv()
    response["ok"]
    return dict(response)


def sample_with_central_vpt(
    payload: Mapping[str, Any],
    *,
    episode_index: int,
    phase: str,
    obs: Any,
    aux: np.ndarray,
    reset_state: bool,
    deterministic: bool,
    collect_vpt_input: bool,
    predict_value: bool,
    task_index: int = 0,
    head_index: Optional[int] = None,
) -> Tuple[Dict[str, int], bool, Dict[str, np.ndarray]]:
    checkpoint = str(payload.get("checkpoint") or "")
    actor_index = _central_vpt_actor_index(
        episode_index,
        checkpoint,
        payload.get("central_vpt_checkpoint_actor_map"),
    )
    initial_state_path = str(payload.get("start_vpt_state_path") or "") if reset_state else ""
    response = _central_vpt_rpc(
        actor_index,
        {
            "cmd": "infer",
            "checkpoint": checkpoint,
            "state_key": _central_vpt_state_key(payload, episode_index, phase),
            "reset_state": bool(reset_state),
            "initial_state_path": initial_state_path,
            "obs": _compact_vpt_observation(obs),
            "aux": np.asarray(aux, dtype=np.float32),
            "deterministic": bool(deterministic),
            "collect_vpt_input": bool(collect_vpt_input),
            "predict_value": bool(predict_value),
            "task_index": int(task_index),
            "head_index": int(task_index if head_index is None else head_index),
            **({"policy_sampling_seed": int(payload["policy_sampling_seed"])}
               if "policy_sampling_seed" in payload else {}),
            **({"policy_condition_sampling_seed": int(payload["policy_condition_sampling_seed"])}
               if "policy_condition_sampling_seed" in payload else {}),
        },
    )
    action = dict(response["action"])
    transition = dict(response["transition"])
    transition["aux"] = np.asarray(transition["aux"], dtype=np.float32)
    transition["latent"] = np.asarray(transition["latent"], dtype=np.float16)
    transition["base_buttons"] = np.asarray(transition["base_buttons"], dtype=np.float16)
    transition["base_camera"] = np.asarray(transition["base_camera"], dtype=np.float16)
    transition["old_buttons"] = np.asarray(transition["old_buttons"], dtype=np.float16)
    transition["old_camera"] = np.asarray(transition["old_camera"], dtype=np.float16)
    transition["buttons"] = np.asarray(transition["buttons"], dtype=np.int64)
    transition["camera"] = np.asarray(transition["camera"], dtype=np.int64)
    transition["old_logprob"] = np.asarray(transition["old_logprob"], dtype=np.float32)
    if "value_prediction" in transition:
        transition["value_prediction"] = np.asarray(transition["value_prediction"], dtype=np.float32)
    if "vpt_image" in transition:
        transition["vpt_image"] = np.asarray(transition["vpt_image"], dtype=np.uint8)
    return action, response["state_present"], transition


def clear_central_vpt_episode_state(payload: Mapping[str, Any], episode_index: int) -> None:
    if not _CENTRAL_VPT_ADDRESSES:
        return
    actor_index = _central_vpt_actor_index(
        episode_index,
        str(payload.get("checkpoint") or ""),
        payload.get("central_vpt_checkpoint_actor_map"),
    )
    _central_vpt_rpc(
        actor_index,
        {
            "cmd": "clear_prefix",
            "prefix": f"{payload.get('checkpoint')}:{int(episode_index)}:",
        },
    )


def save_central_vpt_episode_state(
    payload: Mapping[str, Any],
    episode_index: int,
    phase: str,
    path: str | Path,
) -> str:
    """Ask the owning central actor to atomically persist one episode state."""

    checkpoint = str(payload.get("checkpoint") or "")
    actor_index = _central_vpt_actor_index(
        episode_index,
        checkpoint,
        payload.get("central_vpt_checkpoint_actor_map"),
    )
    response = _central_vpt_rpc(
        actor_index,
        {
            "cmd": "save_state",
            "state_key": _central_vpt_state_key(payload, episode_index, phase),
            "path": str(path),
        },
    )
    return str(Path(response["path"]).resolve())


def _merge_vpt_actor_input(vpt_policy: Any, observations: Sequence[Any]) -> Dict[str, Any]:
    prepared = [prepare_vpt_observation(obs) for obs in observations]
    return merge_policy_observations(vpt_policy, prepared)


def _state_for_actor_request(vpt_policy: Any, state_cache: Dict[str, List[torch.Tensor]], request: Mapping[str, Any]) -> List[torch.Tensor]:
    key = str(request["state_key"])
    if bool(request["reset_state"]) or key not in state_cache:
        initial_state_path = str(request["initial_state_path"])
        if initial_state_path:
            state = load_vpt_recurrent_state(initial_state_path, device=str(vpt_policy.device))
            if state is not None:
                return state
        prepared = prepare_vpt_observation(request["obs"])
        return initial_policy_state(vpt_policy, 1, [observation_policy_condition(prepared)])
    return state_cache[key]


def _apply_central_actor_checkpoint(vpt_policy: Any, checkpoint: str | Path, state_cache: Dict[str, List[torch.Tensor]], current_key: Optional[Tuple[str, int, int]]) -> Tuple[str, int, int]:
    if not str(checkpoint):
        update_key = ("__base_vpt__", 0, 0)
        if current_key != update_key:
            state_cache.clear()
        return update_key
    source = Path(checkpoint)
    stat = source.stat()
    update_key = (str(source), int(stat.st_size), int(stat.st_mtime_ns))
    if current_key != update_key:
        load_vpt_state_from_checkpoint(vpt_policy, source, device=str(vpt_policy.device))
        state_cache.clear()
    return update_key


def _process_central_vpt_batch(
    vpt_policy: Any,
    state_cache: Dict[str, List[torch.Tensor]],
    requests: Sequence[Mapping[str, Any]],
    condition_cache: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    requests, sampled_conditions = _condition_central_vpt_requests(
        vpt_policy, state_cache, condition_cache, requests,
    )
    input_bt = _merge_vpt_actor_input(vpt_policy, [request["obs"] for request in requests])
    states = [_state_for_actor_request(vpt_policy, state_cache, request) for request in requests]
    state = vpt_policy.merge_state(states)
    with torch.inference_mode():
        head_indices = torch.as_tensor(
            [int(request.get("head_index", request["task_index"])) for request in requests],
            dtype=torch.long,
            device=vpt_policy.device,
        )
        output = forward_policy(vpt_policy, input_bt, state, head_indices=head_indices)
        pi_h = output.pi_latent
        state_out = output.state_out
        policy_logits = output.logits
        logits = apply_action_profiles(
            {"buttons": policy_logits["buttons"][:, 0:1], "camera": policy_logits["camera"][:, 0:1]},
            [observation_action_profile(request["obs"]) for request in requests],
        )
        frozen_logits = apply_action_profiles(
            {"buttons": output.base_logits["buttons"][:, 0:1], "camera": output.base_logits["camera"][:, 0:1]},
            [observation_action_profile(request["obs"]) for request in requests],
        )
        action = _sample_policy_actions(
            vpt_policy.pi_head, logits,
            deterministic=bool(requests[0]["deterministic"]),
            sampling_seeds=(
                [int(request["policy_sampling_seed"]) for request in requests]
                if "policy_sampling_seed" in requests[0] else None
            ),
        )
        old_logprob = vpt_policy.pi_head.logprob(action, logits).reshape(-1).detach()
        value_predictions = None
        if bool(requests[0]["predict_value"]):
            value_norm = output.value_norm[:, 0].reshape(-1)
            value_predictions = vpt_policy.value_head.denormalize(value_norm.reshape(-1, 1)).reshape(-1).detach()
    split_states = vpt_policy.split_state(state_out, len(requests))
    responses: List[Dict[str, Any]] = []
    for index, request in enumerate(requests):
        state_key = str(request["state_key"])
        state_cache[state_key] = split_states[index]
        action_i = {
            "buttons": action["buttons"][index : index + 1],
            "camera": action["camera"][index : index + 1],
        }
        env_action = _env_action_from_sample(action_i)
        action_profile = observation_action_profile(request["obs"])
        transition: Dict[str, Any] = {
            "latent": (
                pi_h[index, 0].detach().cpu().numpy().astype(np.float16)
                if pi_h is not None
                else np.zeros((1,), dtype=np.float16)
            ),
            "aux": np.asarray(request["aux"], dtype=np.float32),
            "value_latent": output.value_latent[index, 0].detach().cpu().numpy().astype(np.float16),
            "base_buttons": compact_action_profile_logits(
                frozen_logits["buttons"][index, 0], action_profile
            ).detach().cpu().numpy().astype(np.float16),
            "base_camera": frozen_logits["camera"][index, 0].detach().cpu().numpy().astype(np.float16),
            "old_buttons": compact_action_profile_logits(
                logits["buttons"][index, 0], action_profile
            ).detach().cpu().numpy().astype(np.float16),
            "old_camera": logits["camera"][index, 0].detach().cpu().numpy().astype(np.float16),
            "buttons": np.asarray([env_action["buttons"]], dtype=np.int64),
            "camera": np.asarray([env_action["camera"]], dtype=np.int64),
            "old_logprob": np.asarray(old_logprob[index].detach().cpu().item(), dtype=np.float32),
            "task_index": int(request["task_index"]),
            "head_index": int(request.get("head_index", request["task_index"])),
        }
        if bool(request["collect_vpt_input"]):
            transition["vpt_image"] = input_bt["image"][index, 0].detach().cpu().numpy().astype(np.uint8)
        if value_predictions is not None:
            transition["value_prediction"] = np.asarray(value_predictions[index].cpu().item(), dtype=np.float32)
        if sampled_conditions[index] is not None:
            transition["policy_condition"] = sampled_conditions[index]
        responses.append({"ok": True, "action": env_action, "state_present": True, "transition": transition})
    return responses


def _sample_rollout_condition(
    policy: Any, condition: Mapping[str, Any], sampling_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Optionally pair a stochastic prior draw without changing actor RNG."""
    if sampling_seed is None:
        return sample_rollout_policy_condition(policy, condition)
    device = torch.device(policy.device)
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(int(sampling_seed))
        else:
            torch.manual_seed(int(sampling_seed))
        return sample_rollout_policy_condition(policy, condition)


def _condition_central_vpt_requests(
    policy: Any,
    state_cache: Mapping[str, Any],
    condition_cache: Optional[Dict[str, Dict[str, Any]]],
    requests: Sequence[Mapping[str, Any]],
) -> Tuple[List[Mapping[str, Any]], List[Optional[Dict[str, Any]]]]:
    prepared, sampled = [], []
    for request in requests:
        condition = observation_policy_condition(request["obs"])
        fresh = None
        if condition is not None and not condition.get("prior_deterministic", True):
            key = str(request["state_key"])
            if bool(request["reset_state"]) or key not in state_cache:
                fresh = _sample_rollout_condition(policy, condition, request.get("policy_condition_sampling_seed"))
                condition_cache[key] = fresh
            request = dict(request, obs=dict(request["obs"], condition=condition_cache[key]))
        prepared.append(request)
        sampled.append(fresh)
    return prepared, sampled


def _central_vpt_actor_main(
    address: str,
    device: str,
    model_path: Optional[str],
    weights_path: Optional[str],
    policy_backend: str,
    steve1_model_path: Optional[str],
    batch_size: int,
    max_wait_seconds: float,
    torch_threads: int,
    estimated_actor_bytes: int = 0,
    fixed_checkpoint: Optional[str] = None,
) -> None:
    limit_torch_cpu_threads(int(torch_threads))
    if str(device).startswith("cuda"):
        configure_rollout_cuda(device)
    Path(address).unlink(missing_ok=True)

    state_cache: Dict[str, List[torch.Tensor]] = {}
    condition_cache: Dict[str, Dict[str, Any]] = {}
    checkpoint_key: Optional[Tuple[str, int, int]] = None
    fixed_checkpoint_value = None if fixed_checkpoint is None else str(fixed_checkpoint)
    vpt_policy = _load_vpt(
        str(device),
        model_path,
        weights_path,
        policy_backend,
        steve1_model_path,
    )
    if str(device).startswith("cuda") and int(estimated_actor_bytes) > 0:
        print(
            json.dumps(
                {
                    "central_vpt_actor_cuda_prewarm": _prewarm_central_actor_cuda_cache(
                        str(device),
                        int(estimated_actor_bytes),
                    )
                },
                sort_keys=True,
            ),
            flush=True,
        )
    if fixed_checkpoint_value is not None:
        checkpoint_key = _apply_central_actor_checkpoint(vpt_policy, fixed_checkpoint_value, state_cache, checkpoint_key)
    request_queue: "queue.Queue[Tuple[Any, Dict[str, Any]]]" = queue.Queue()
    stop_event = threading.Event()
    listener = Listener(address, family="AF_UNIX")

    def handle_connection(conn: Any) -> None:
        while not stop_event.is_set():
            try:
                request = conn.recv()
            except EOFError:
                break
            if not isinstance(request, Mapping):
                conn.send({"ok": False, "error": f"invalid request type: {type(request)!r}"})
                continue
            request_queue.put((conn, dict(request)))
        conn.close()

    def accept_connections() -> None:
        while not stop_event.is_set():
            try:
                conn = listener.accept()
            except Exception:
                if not stop_event.is_set():
                    time.sleep(0.05)
                continue
            threading.Thread(target=handle_connection, args=(conn,), daemon=True).start()

    accept_thread = threading.Thread(target=accept_connections, daemon=True)
    accept_thread.start()
    pending: List[Tuple[Any, Dict[str, Any]]] = []
    try:
        while not stop_event.is_set():
            if pending:
                conn, request = pending.pop(0)
            else:
                try:
                    conn, request = request_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
            cmd = str(request["cmd"])
            batch_items: List[Tuple[Any, Dict[str, Any]]] = [(conn, request)]
            if cmd == "ping":
                conn.send({"ok": True, "device": str(device)})
                continue
            if cmd == "shutdown":
                conn.send({"ok": True})
                stop_event.set()
                break
            if cmd == "clear_prefix":
                prefix = str(request["prefix"])
                for key in [key for key in state_cache if key.startswith(prefix)]:
                    state_cache.pop(key, None)
                    condition_cache.pop(key, None)
                conn.send({"ok": True})
                continue
            if cmd == "save_state":
                state_key = str(request["state_key"])
                state = state_cache[state_key]
                path = save_vpt_recurrent_state(str(request["path"]), state)
                conn.send({"ok": True, "path": path})
                continue
            if cmd != "infer":
                conn.send({"ok": False, "error": f"unknown central VPT command: {cmd}"})
                continue

            requested_checkpoint = str(request["checkpoint"])
            checkpoint = requested_checkpoint if fixed_checkpoint_value is None else fixed_checkpoint_value
            deterministic = bool(request["deterministic"])
            collect_vpt_input = bool(request["collect_vpt_input"])
            start = time.time()
            while (
                len(batch_items) < int(batch_size)
                and time.time() - start < float(max_wait_seconds)
            ):
                timeout = max(0.0, float(max_wait_seconds) - (time.time() - start))
                try:
                    next_conn, next_request = request_queue.get(timeout=timeout)
                except queue.Empty:
                    break
                if (
                    str(next_request["cmd"]) == "infer"
                    and str(next_request["checkpoint"]) == checkpoint
                    and bool(next_request["deterministic"]) == deterministic
                    and bool(next_request["collect_vpt_input"]) == collect_vpt_input
                    and bool(next_request["predict_value"]) == bool(request["predict_value"])
                ):
                    batch_items.append((next_conn, next_request))
                else:
                    pending.append((next_conn, next_request))
                    break

            if fixed_checkpoint_value is None:
                previous_checkpoint_key = checkpoint_key
                checkpoint_key = _apply_central_actor_checkpoint(vpt_policy, checkpoint, state_cache, checkpoint_key)
                if checkpoint_key != previous_checkpoint_key:
                    condition_cache.clear()
            responses = _process_central_vpt_batch(
                vpt_policy, state_cache, [item[1] for item in batch_items], condition_cache,
            )
            for (response_conn, _request), response in zip(batch_items, responses):
                response_conn.send(response)
    finally:
        stop_event.set()
        listener.close()
        Path(address).unlink(missing_ok=True)


def _auto_central_actor_cuda_indices(args: argparse.Namespace, visible: int) -> List[int]:
    """Return balanced auto-placement candidates, excluding the trainer GPU.

    Evaluation uses every visible GPU. Training excludes the trainer GPU when
    another device is available.
    """

    candidates = list(range(max(0, int(visible))))
    if len(candidates) <= 1 or not hasattr(args, "train_device"):
        return candidates
    requested = str(args.train_device).strip().lower()
    train_index: Optional[int] = None
    if requested in {"auto", "cuda"}:
        train_index = 0
    elif requested.startswith("cuda:"):
        train_index = int(requested.split(":", 1)[1])
    if train_index in candidates:
        candidates.remove(int(train_index))
    return candidates


def central_vpt_actor_estimated_bytes(args: argparse.Namespace) -> int:
    """Estimate one centralized actor's complete CUDA working set.

    Serialized VPT weights do not include the CUDA context or batched-inference
    cache.  The 2x actor uses about 2.38 GiB at runtime for a 0.93 GiB weights
    asset, so three times the serialized size provides a conservative slot.
    ``reserve_cuda_memory_worker_gb`` remains a user-configurable floor.
    """

    configured_bytes = int(
        max(0.0, float(getattr(args, "reserve_cuda_memory_worker_gb", 1.5)))
        * 1024**3
    )
    backend = str(args.policy_backend)
    weights_bytes = 0
    if backend == "vpt":
        weights_bytes = int(Path(args.vpt_weights_path).stat().st_size)
    return max(configured_bytes, 3 * weights_bytes, 1)


def _prewarm_central_actor_cuda_cache(device: str, estimated_actor_bytes: int) -> Dict[str, Any]:
    """Claim an actor's peak in its reusable PyTorch cache at startup.

    The placement estimate includes the CUDA context while
    ``torch.cuda.memory_reserved`` does not.  Keep 512 MiB of the estimate for
    that context and claim the remainder in the actor's caching allocator.
    Clearing the temporary tensors makes the reservation reusable by inference
    without returning it to other processes.
    """

    cuda_device = torch.device(device)
    context_allowance = 512 * 1024**2
    target_reserved = max(0, int(estimated_actor_bytes) - context_allowance)
    reserved_before = int(torch.cuda.memory_reserved(cuda_device))
    required = max(0, target_reserved - reserved_before)
    chunks: List[torch.Tensor] = []
    allocated = 0
    while allocated < required:
        request = min(256 * 1024**2, required - allocated)
        chunk = torch.empty((int(request),), dtype=torch.uint8, device=cuda_device)
        chunk.zero_()
        chunks.append(chunk)
        allocated += int(request)
    torch.cuda.synchronize(cuda_device)
    chunks.clear()
    reserved_after = int(torch.cuda.memory_reserved(cuda_device))
    return {
        "device": str(device),
        "estimated_actor_gb": round(int(estimated_actor_bytes) / 1024**3, 3),
        "target_reserved_gb": round(target_reserved / 1024**3, 3),
        "reserved_before_gb": round(reserved_before / 1024**3, 3),
        "reserved_after_gb": round(reserved_after / 1024**3, 3),
        "allocated_for_prewarm_gb": round(allocated / 1024**3, 3),
    }


def _cuda_free_memory_by_index(indices: Sequence[int]) -> Dict[int, int]:
    """Read process-visible free CUDA memory without creating CUDA contexts."""

    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.free",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    physical: Dict[str, int] = {}
    uuids: Dict[str, int] = {}
    for raw_line in completed.stdout.splitlines():
        columns = [column.strip() for column in raw_line.split(",")]
        if len(columns) != 3:
            continue
        physical[columns[0]] = int(float(columns[2])) * 1024**2
        uuids[columns[1]] = int(float(columns[2])) * 1024**2

    visible_raw = str(os.environ.get("CUDA_VISIBLE_DEVICES") or "").strip()
    visible_tokens = [token.strip() for token in visible_raw.split(",") if token.strip()]
    free_memory: Dict[int, int] = {}
    for logical_index in indices:
        logical_index = int(logical_index)
        token = visible_tokens[logical_index] if visible_tokens else str(logical_index)
        if token in physical:
            free_memory[logical_index] = physical[token]
            continue
        free_memory[logical_index] = next(
            value
            for uuid, value in uuids.items()
            if uuid == token or uuid.startswith(token)
        )
    return free_memory


def _place_central_actors_by_free_memory(
    args: argparse.Namespace,
    candidates: Sequence[int],
    count: int,
) -> List[str]:
    """Place every actor on a GPU with enough measured free memory."""

    candidate_indices = [int(index) for index in candidates]
    if not candidate_indices:
        return []
    # The 2x VPT actor measured 2.38 GiB at runtime for a 0.93 GiB weights
    # asset.  Three times the serialized size leaves headroom for its CUDA
    # context and batched-inference cache without hard-coding a model-specific
    # number of gigabytes.
    estimated_actor_bytes = central_vpt_actor_estimated_bytes(args)
    remaining = _cuda_free_memory_by_index(candidate_indices)
    selected: List[str] = []
    for _index in range(int(count)):
        eligible = [index for index in candidate_indices if remaining[index] >= estimated_actor_bytes]
        device_index = max(eligible, key=lambda item: (remaining[item], -item))
        selected.append(f"cuda:{device_index}")
        remaining[device_index] -= estimated_actor_bytes
    return selected


def central_vpt_actor_devices(
    args: argparse.Namespace,
    count: int,
    *,
    visible_count: Optional[int] = None,
) -> List[str]:
    """Resolve centralized actor devices consistently for execution/planning."""

    raw = str(args.rollout_vpt_actor_devices).strip()
    if raw.lower() != "auto":
        devices = [item.strip() for item in raw.split(",") if item.strip()]
        return [devices[index % len(devices)] for index in range(int(count))]
    visible = visible_cuda_count() if visible_count is None else max(0, int(visible_count))
    candidates = _auto_central_actor_cuda_indices(args, visible)
    if visible_count is None:
        return _place_central_actors_by_free_memory(args, candidates, count)
    return [f"cuda:{candidates[index % len(candidates)]}" for index in range(int(count))]


def _parse_central_actor_devices(args: argparse.Namespace, count: int) -> List[str]:
    reserved_devices = list(getattr(args, "_reserved_rollout_vpt_actor_devices", []) or [])
    if reserved_devices:
        return [str(device) for device in reserved_devices]
    return central_vpt_actor_devices(args, count)


class _CentralVPTActorPool:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.fixed_checkpoints = [
            str(checkpoint)
            for checkpoint in list(args.rollout_vpt_actor_checkpoints)
        ]
        self.count = (
            len(self.fixed_checkpoints)
            if self.fixed_checkpoints
            else int(args.rollout_vpt_actor_count)
        )
        self.addresses: List[str] = []
        self.processes: List[mp.Process] = []

    def __enter__(self) -> "_CentralVPTActorPool":
        if self.count <= 0:
            return self
        ctx = mp_context(self.args)
        devices = _parse_central_actor_devices(self.args, self.count)
        estimated_actor_bytes = central_vpt_actor_estimated_bytes(self.args)
        prefix = f"vpt_actor_{os.getpid()}_{int(time.time() * 1000)}"
        for index in range(self.count):
            address = str(Path(tempfile.gettempdir()) / f"{prefix}_{index}.sock")
            self.addresses.append(address)
            fixed_checkpoint = self.fixed_checkpoints[index] if self.fixed_checkpoints else None
            process = ctx.Process(
                target=_central_vpt_actor_main,
                args=(
                    address,
                    devices[index],
                    self.args.vpt_model_path,
                    self.args.vpt_weights_path,
                    str(self.args.policy_backend),
                    self.args.steve1_model_path,
                    int(self.args.rollout_vpt_actor_batch_size),
                    float(self.args.rollout_vpt_actor_max_wait_seconds),
                    int(self.args.torch_threads),
                    int(estimated_actor_bytes),
                    fixed_checkpoint,
                ),
            )
            process.daemon = True
            process.start()
            self.processes.append(process)
        deadline = time.time() + float(
            self.args.rollout_vpt_actor_start_timeout_seconds
        )
        for index, address in enumerate(self.addresses):
            while True:
                if not self.processes[index].is_alive():
                    subprocess.CompletedProcess(
                        ["central_vpt_actor", str(index)],
                        int(self.processes[index].exitcode or 1),
                    ).check_returncode()
                if Path(address).exists():
                    try:
                        conn = Client(address, family="AF_UNIX")
                        conn.send({"cmd": "ping"})
                        response = conn.recv()
                        conn.close()
                        if isinstance(response, Mapping) and response.get("ok"):
                            break
                    except Exception:
                        pass
                if time.time() >= deadline:
                    self._shutdown()
                    subprocess.CompletedProcess(
                        ["central_vpt_actor", str(index)],
                        124,
                    ).check_returncode()
                time.sleep(0.1)
        print(
            json.dumps(
                {
                    "central_vpt_actors": [
                        {
                            "index": index,
                            "device": devices[index],
                            "address": address,
                            "fixed_checkpoint": self.fixed_checkpoints[index] if self.fixed_checkpoints else None,
                        }
                        for index, address in enumerate(self.addresses)
                    ]
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return self

    def _shutdown(self) -> None:
        for address in self.addresses:
            try:
                conn = Client(address, family="AF_UNIX")
                conn.send({"cmd": "shutdown"})
                conn.recv()
                conn.close()
            except Exception:
                pass
        for process in self.processes:
            process.join(timeout=5.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5.0)
            if process.is_alive():
                process.kill()
                process.join()
        for address in self.addresses:
            Path(address).unlink(missing_ok=True)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._shutdown()


@contextmanager
def rollout_executor(args: argparse.Namespace, max_workers: int):
    if central_vpt_enabled(args):
        with _CentralVPTActorPool(args) as actor_pool:
            checkpoint_actor_map = dict(
                args.rollout_vpt_actor_checkpoint_map
            )
            with ProcessPoolExecutor(
                max_workers=max_workers,
                mp_context=mp_context(args),
                initializer=_init_central_vpt_client,
                initargs=(actor_pool.addresses, checkpoint_actor_map),
            ) as executor:
                yield executor
        return
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=mp_context(args)) as executor:
        yield executor


def patch_minestudio_text_sample_dtype() -> None:
    from minestudio.simulator.minerl.herobraine.hero import spaces as hero_spaces

    text_cls = getattr(hero_spaces, "Text", None)
    if text_cls is None or getattr(text_cls, "_rl_text_dtype_patch", False):
        return

    def sample(self: Any) -> np.ndarray:
        import string

        total_strings = int(math.floor(np.prod(self.shape)))
        strings = [
            "".join(random.choice(string.ascii_lowercase) for _ in range(random.randint(0, self.MAX_STR_LEN)))
            for _ in range(total_strings)
        ]
        return np.asarray(np.reshape(strings, self.shape), dtype=np.unicode_)

    text_cls.sample = sample
    text_cls._rl_text_dtype_patch = True


def _cleanup_minestudio_instances_for_current_process() -> None:
    """Remove stale MineStudio Java instances owned by this worker process."""

    import minestudio.simulator.minerl.env.database_manager as database_manager

    database = getattr(database_manager, "database", None)
    if database is None:
        return
    current_pid = os.getpid()
    for instance_uuid in list(database.get("instance_list", [])):
        record = database.get(instance_uuid)
        if getattr(record, "parent_pid", None) == current_pid:
            database_manager.check_instance(str(instance_uuid), force_remove=True)


def close_worker_env(env: Any, *, persistent: bool = False) -> None:
    if persistent:
        return
    # MineRL kills its process group but does not wait for the launcher shell.
    # Retain the handles before close() removes the instances from its pool.
    processes = [instance.minecraft_process for instance in env.env.instances
                 if not instance.existing and instance.minecraft_process is not None]
    try:
        env.close()
    finally:
        _cleanup_minestudio_instances_for_current_process()
        for process in processes:
            process.wait(timeout=10)


def _close_persistent_worker_env() -> None:
    global _WORKER_PERSISTENT_ENV
    if _WORKER_PERSISTENT_ENV is None:
        return
    env, _args, _preferred_biome = _WORKER_PERSISTENT_ENV
    _WORKER_PERSISTENT_ENV = None
    close_worker_env(env)


def _reset_persistent_benchmark_episode(
    seed: int,
    max_steps: int,
    simulator_jar: Optional[str],
    request_voxels: bool,
    voxel_range: Sequence[int],
    voxel_feature_interval: int,
    voxel_feature_cache_ttl: int,
    target_phase: str,
    benchmark_case: Mapping[str, Any],
) -> Tuple[Any, Any, Dict[str, Any], argparse.Namespace, Dict[str, Any]]:
    from minestudio.simulator.callbacks import HardResetCallback
    from ..benchmarks.jarvis1.environment import engine_world_seed, episode_commands

    env, previous_args, _preferred_biome = _WORKER_PERSISTENT_ENV  # type: ignore[misc]
    sim = env.sim
    hard_reset = next(
        (callback for callback in sim.callbacks if isinstance(callback, HardResetCallback)),
        None,
    )
    reset_position = benchmark_case.get("spawn_position")
    world_seed = engine_world_seed(benchmark_case)
    if reset_position:
        spawn = {
            "seed": world_seed,
            "position": list(reset_position),
        }
        if hard_reset is None:
            sim.callbacks.insert(0, HardResetCallback([spawn]))
        else:
            hard_reset.spawn_positions = [spawn]
    else:
        sim.callbacks = [
            callback
            for callback in sim.callbacks
            if not isinstance(callback, HardResetCallback)
        ]
    sim.env.seed(world_seed)
    obs, env_info = sim.reset()
    for command in episode_commands(benchmark_case):
        raw_obs, _reward, _done, raw_info = sim.env.execute_cmd(command)
        obs, env_info = sim._wrap_obs_info(raw_obs, raw_info)
    for _ in range(20):
        raw_obs, _reward, _done, raw_info = sim.env.step(sim.env.action_space.no_op())
        obs, env_info = sim._wrap_obs_info(raw_obs, raw_info)
    obs, env_info = env.reset_case(benchmark_case, obs=obs, info=env_info)

    args = runtime_args(
        seed,
        max_steps,
        simulator_jar,
        request_voxels,
        voxel_range,
        voxel_feature_interval,
        voxel_feature_cache_ttl,
        malmo_port=previous_args.malmo_port,
    )
    args.mode = "fresh_start"
    args.checkpoint = None
    args.target_skill = str(target_phase)
    run_id = f"models_phase_rl_{target_phase}_seed_{seed}"
    info = build_episode_context(args, seed, run_id, {}, {})
    info = merge_environment_info(info, env_info, args, allow_voxel_update=True)
    info = merge_benchmark_info(info, env_info)
    return env, obs, info, args, {}


def _init_worker_episode(
    seed: int,
    max_steps: int,
    simulator_jar: Optional[str],
    request_voxels: bool,
    voxel_range: Sequence[int],
    voxel_feature_interval: int,
    voxel_feature_cache_ttl: int,
    target_phase: str,
    start_checkpoint: Optional[str],
    malmo_port: Optional[int],
    benchmark_case: Optional[Mapping[str, Any]] = None,
) -> Tuple[Any, Any, Dict[str, Any], argparse.Namespace, Dict[str, Any]]:
    checkpoint_data = load_checkpoint(start_checkpoint) if start_checkpoint else {}
    if checkpoint_data:
        source_seed = int(checkpoint_data["checkpoint_source_seed"])
        seed = source_seed
    args = runtime_args(
        seed,
        max_steps,
        simulator_jar,
        request_voxels,
        voxel_range,
        voxel_feature_interval,
        voxel_feature_cache_ttl,
        malmo_port=malmo_port,
    )
    args.mode = "checkpoint_start" if checkpoint_data else "fresh_start"
    args.checkpoint = str(start_checkpoint) if start_checkpoint else None
    args.target_skill = str(target_phase)
    run_id = f"models_phase_rl_{target_phase}_seed_{seed}"
    info = build_episode_context(args, seed, run_id, checkpoint_data, {})
    if benchmark_case:
        env, obs, env_info = initialize_benchmark_episode(
            args=args,
            checkpoint_data=checkpoint_data,
            case=benchmark_case,
        )
    else:
        env = create_environment(args, seed, checkpoint_data)
        obs, env_info = env.reset()
    info = merge_environment_info(info, env_info, args, allow_voxel_update=True)
    info = merge_benchmark_info(info, env_info)
    return env, obs, info, args, checkpoint_data


def init_worker_episode(
    seed: int,
    max_steps: int,
    simulator_jar: Optional[str],
    request_voxels: bool,
    voxel_range: Sequence[int],
    voxel_feature_interval: int,
    voxel_feature_cache_ttl: int,
    target_phase: str,
    start_checkpoint: Optional[str],
    malmo_port_base: Optional[int],
    malmo_port_pool_size: int,
    malmo_port_stride: int,
    episode_index: int,
    benchmark_case: Optional[Mapping[str, Any]] = None,
    persistent_lane: bool = False,
) -> Tuple[Any, Any, Dict[str, Any], argparse.Namespace, Dict[str, Any]]:
    global _WORKER_PERSISTENT_ENV
    benchmark_case = dict(benchmark_case or {})
    requested_biome = (
        str(benchmark_case.get("preferred_spawn_biome") or "")
        if persistent_lane and not benchmark_case.get("spawn_position")
        else ""
    )
    if (
        persistent_lane
        and _WORKER_PERSISTENT_ENV is not None
        and requested_biome
        and _WORKER_PERSISTENT_ENV[2] != requested_biome
    ):
        _close_persistent_worker_env()
    if persistent_lane and _WORKER_PERSISTENT_ENV is not None:
        try:
            return _reset_persistent_benchmark_episode(
                seed,
                max_steps,
                simulator_jar,
                request_voxels,
                voxel_range,
                voxel_feature_interval,
                voxel_feature_cache_ttl,
                target_phase,
                benchmark_case,
            )
        except (OSError, RuntimeError) as error:
            if (
                isinstance(error, RuntimeError)
                and str(error) != "Attempted to step an environment server with done=True"
            ):
                raise
            _close_persistent_worker_env()
    used_malmo_lanes: set[int] = set()
    for attempt in range(1, 4):
        malmo_port, _slot, _lane = _malmo_port_for_worker_attempt(
            malmo_port_base,
            malmo_port_pool_size,
            malmo_port_stride,
            episode_index,
            used_malmo_lanes,
        )
        try:
            episode = _init_worker_episode(
                seed,
                max_steps,
                simulator_jar,
                request_voxels,
                voxel_range,
                voxel_feature_interval,
                voxel_feature_cache_ttl,
                target_phase,
                start_checkpoint,
                malmo_port,
                benchmark_case,
            )
            if persistent_lane:
                _WORKER_PERSISTENT_ENV = (episode[0], episode[3], requested_biome)
                atexit.register(_close_persistent_worker_env)
            return episode
        except (ConnectionError, OSError, RuntimeError, TypeError) as error:
            retryable = (
                not isinstance(error, (RuntimeError, TypeError))
                or "Address already in use" in str(error)
                or "a bytes-like object is required, not 'NoneType'" in str(error)
            )
            _cleanup_minestudio_instances_for_current_process()
            if not retryable or attempt == 3:
                raise
            print(
                json.dumps(
                    {
                        "minecraft_mission_reset_retry": attempt,
                        "episode_index": int(episode_index),
                        "malmo_port": malmo_port,
                        "error": f"{type(error).__name__}: {error}",
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    raise AssertionError("unreachable")


def write_phase_end_checkpoint(
    run_dir: str,
    env: Any,
    seed: int,
    phase: str,
    step: int,
    info: Mapping[str, Any],
    index: int,
) -> Dict[str, Any]:
    checkpoint_run_dir = Path(run_dir)
    (checkpoint_run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    path = save_checkpoint(
        checkpoint_run_dir,
        env,
        int(seed),
        str(phase),
        int(step),
        dict(info),
        int(index),
    )
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        "checkpoint_path": str(path),
        "checkpoint_kind": data.get("checkpoint_kind"),
        "world_path": data.get("world_path"),
    }


def _bind_vpt_state_to_checkpoint_json(checkpoint_path: str | Path, state_path: str | Path) -> None:
    """Record the attached recurrent state in the world checkpoint metadata."""

    checkpoint = Path(checkpoint_path)
    data = json.loads(checkpoint.read_text(encoding="utf-8"))
    state = dict(data.get("state") or {}) if isinstance(data.get("state"), Mapping) else {}
    state["vpt"] = {
        "path": str(state_path),
        "format": "torch",
        "format_version": 1,
    }
    data["state"] = state
    temporary = checkpoint.with_name(f".{checkpoint.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, checkpoint)


def attach_phase_end_vpt_state(
    checkpoint: Dict[str, Any],
    *,
    payload: Mapping[str, Any],
    episode_index: int,
    phase: str,
    state: Any,
) -> Dict[str, Any]:
    """Persist and bind the VPT state corresponding to a saved world boundary."""

    checkpoint_path = str(checkpoint["checkpoint_path"])
    state_path = Path(checkpoint_path).with_suffix(".vpt_state.pt")
    if central_vpt_enabled(payload):
        saved_path = save_central_vpt_episode_state(payload, episode_index, phase, state_path)
    else:
        saved_path = save_vpt_recurrent_state(state_path, state)
    _bind_vpt_state_to_checkpoint_json(checkpoint_path, saved_path)
    checkpoint["vpt_state_path"] = str(saved_path)
    return checkpoint


def claim_phase_end_checkpoint_save(run_dir: str, claim_key: str) -> bool:
    if not run_dir or not claim_key:
        return True
    safe_key = "".join(
        ch if ch.isalnum() or ch in {"-", "_", "."} else "_"
        for ch in str(claim_key)
    )
    path = Path(run_dir) / "_checkpoint_claims" / f"{safe_key}.claim"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump({"pid": os.getpid(), "timestamp": time.time(), "claim_key": str(claim_key)}, handle, sort_keys=True)
    return True


def random_seed_list(count: int) -> List[int]:
    rng = random.SystemRandom()
    seeds: List[int] = []
    seen: set[int] = set()
    while len(seeds) < int(count):
        seed = rng.randint(1, 2_000_000_000)
        if seed not in seen:
            seeds.append(seed)
            seen.add(seed)
    return seeds


def visible_cuda_count() -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        devices = [item.strip() for item in visible.split(",") if item.strip()]
        if devices:
            return len(devices)
    return torch.cuda.device_count()


def _current_worker_index() -> Optional[int]:
    identity = getattr(mp.current_process(), "_identity", ())
    if identity:
        return max(0, int(identity[-1]) - 1)
    return None


def resolve_rollout_device(requested: str, index: int) -> str:
    gpu_count = visible_cuda_count()
    requested = str(requested)
    if requested == "cpu":
        return "cpu"
    if requested.startswith("cuda:"):
        return requested
    if requested in {"auto", "cuda"}:
        worker_index = _current_worker_index()
        if worker_index is not None:
            return f"cuda:{worker_index % gpu_count}"
        return f"cuda:{index % gpu_count}"
    return requested


def stagger_worker_start(
    stagger_seconds: float,
    episode_index: int,
    *,
    once: bool = False,
) -> None:
    global _WORKER_START_STAGGERED
    if once and _WORKER_START_STAGGERED:
        return
    _WORKER_START_STAGGERED = True
    if stagger_seconds <= 0:
        return
    worker_index = _current_worker_index()
    slot = worker_index if worker_index is not None else int(episode_index)
    jitter = random.random() * min(0.25, stagger_seconds)
    time.sleep(max(0.0, float(stagger_seconds)) * max(0, int(slot)) + jitter)


def arm_episode_timeout(max_steps: int) -> Any:
    timeout_seconds = max(600, int(max_steps) * 2)

    def _exit_timeout(_signum: int, _frame: Any) -> None:
        raise TimeoutError(f"Minecraft episode exceeded {timeout_seconds} seconds")

    previous = signal.signal(signal.SIGALRM, _exit_timeout)
    signal.alarm(timeout_seconds)
    return previous


def clear_episode_timeout(previous: Any) -> None:
    signal.alarm(0)
    signal.signal(signal.SIGALRM, previous)


def _malmo_port_for_worker_attempt(
    base: Optional[int],
    pool_size: int,
    stride: int,
    episode_index: int,
    used_lanes: set[int],
) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    if base is None:
        return None, None, None
    base = int(base)
    pool_size = int(pool_size)
    stride = int(stride)

    worker_index = _current_worker_index()
    slot = (worker_index if worker_index is not None else int(episode_index)) % stride
    lane_count = ((pool_size - 1 - slot) // stride) + 1

    if len(used_lanes) < lane_count:
        while True:
            lane = random.randrange(lane_count)
            if lane not in used_lanes:
                break
    else:
        lane = random.randrange(lane_count)
    used_lanes.add(lane)
    return base + slot + lane * stride, slot, lane


def mp_context(args: argparse.Namespace) -> mp.context.BaseContext:
    return mp.get_context(str(args.mp_start_method))
