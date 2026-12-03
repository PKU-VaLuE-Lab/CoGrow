"""Policy initialization and optimizer state for Minecraft PPO."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional
import torch
from ..model.policy_backend import load_policy
from ..model.task_heads import attach_task_heads, task_head_bank
from ..model.vpt_actor import load_vpt_state_from_checkpoint, set_vpt_train_scope, vpt_trainable_parameters
_USE_ARGS_CHECKPOINT = object()


def _build_policy_optimizers(vpt_policy: torch.nn.Module, args: argparse.Namespace) -> Dict[str, torch.optim.Optimizer]:
    include_value_head = str(args.rl_algorithm) == "ppo"
    params = vpt_trainable_parameters(vpt_policy, args.policy_train_scope, include_value_head=include_value_head)
    if getattr(args, "critic_lr", None) is not None:
        trainable = {id(param) for param in params}
        backbone, heads, critic = [], [], []
        for name, param in vpt_policy.named_parameters():
            if id(param) not in trainable:
                continue
            if name.startswith("value_head.") or (name.startswith("task_heads.") and ".value." in name):
                critic.append(param)
            elif name.startswith("task_heads."):
                heads.append(param)
            else:
                backbone.append(param)
        params = [
            {"params": group, "lr": float(lr), "name": name}
            for name, group, lr in (
                ("backbone", backbone, args.vpt_lr),
                ("heads", heads, args.task_head_lr),
                ("critic", critic, args.critic_lr),
            )
            if group
        ]
    elif task_head_bank(vpt_policy) is not None and str(args.policy_train_scope) != "task_heads":
        trainable = {id(param) for param in params}
        backbone, heads = [], []
        for name, param in vpt_policy.named_parameters():
            if id(param) in trainable:
                (heads if name.startswith(("task_heads.", "value_head.")) else backbone).append(param)
        params = [
            {"params": backbone, "lr": float(args.vpt_lr), "name": "backbone"},
            {"params": heads, "lr": float(args.task_head_lr), "name": "heads"},
        ]
    return {
        "policy": torch.optim.AdamW(
            params,
            lr=float(args.vpt_lr),
            weight_decay=float(args.vpt_weight_decay),
        )
    }


def _optimizer_hparam_metrics(optimizer: torch.optim.Optimizer) -> Dict[str, float]:
    groups = list(optimizer.param_groups)
    if not groups:
        return {}
    lrs = [float(group.get("lr", 0.0) or 0.0) for group in groups]
    weight_decays = [float(group.get("weight_decay", 0.0) or 0.0) for group in groups]
    metrics = {
        "learning_rate": float(lrs[0]),
        "weight_decay": float(weight_decays[0]),
    }
    metrics.update({
        f"learning_rate_{group['name']}": float(group["lr"])
        for group in groups if "name" in group
    })
    if len(groups) > 1:
        metrics.update(
            {
                "learning_rate_min": float(min(lrs)),
                "learning_rate_max": float(max(lrs)),
                "weight_decay_min": float(min(weight_decays)),
                "weight_decay_max": float(max(weight_decays)),
            }
        )
    return metrics


def _apply_optimizer_hparams_from_args(
    optimizers: Mapping[str, torch.optim.Optimizer],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    lr = float(args.vpt_lr)
    weight_decay = float(args.vpt_weight_decay)
    group_count = 0
    for optimizer in optimizers.values():
        for group in optimizer.param_groups:
            if group.get("name") == "critic":
                group["lr"] = float(args.critic_lr)
            else:
                group["lr"] = float(args.task_head_lr) if group.get("name") == "heads" else lr
            group["weight_decay"] = weight_decay
            group_count += 1
    return {
        "optimizer_hparams_source": "args_after_resume",
        "optimizer_hparam_group_count": int(group_count),
        "optimizer_hparam_learning_rate": lr,
        "optimizer_hparam_weight_decay": weight_decay,
    }


def _prepare_optimizer_hparams_after_resume(
    optimizers: Mapping[str, torch.optim.Optimizer],
    args: argparse.Namespace,
    optimizer_resume: Mapping[str, Any],
) -> Dict[str, Any]:
    if bool(optimizer_resume.get("optimizer_resumed")) and not bool(
        args.override_optimizer_hparams
    ):
        metrics = _optimizer_hparam_metrics(next(iter(optimizers.values())))
        return {
            "optimizer_hparams_source": "optimizer_checkpoint",
            "optimizer_hparam_group_count": int(sum(len(optimizer.param_groups) for optimizer in optimizers.values())),
            "optimizer_hparam_learning_rate": metrics.get("learning_rate"),
            "optimizer_hparam_weight_decay": metrics.get("weight_decay"),
        }
    return _apply_optimizer_hparams_from_args(optimizers, args)


def save_optimizer_checkpoint(path: str | Path, optimizers: Mapping[str, torch.optim.Optimizer], metadata: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "optimizer_state_dicts": {
                head: optimizer.state_dict()
                for head, optimizer in optimizers.items()
            },
            "metadata": dict(metadata),
        },
        path,
    )


def _init_train_vpt_policy(
    args: argparse.Namespace,
    device: str,
    *,
    checkpoint_path: Any = _USE_ARGS_CHECKPOINT,
) -> torch.nn.Module:
    policy = load_policy(
        str(args.policy_backend),
        device=device,
        vpt_model_path=args.vpt_model_path,
        vpt_weights_path=args.vpt_weights_path,
        steve1_model_path=args.steve1_model_path,
    )
    if int(args.task_head_count) > 0:
        attach_task_heads(
            policy,
            num_tasks=int(args.task_head_count),
            rank=int(args.task_head_rank),
            target_count_dim=int(getattr(args, "task_head_target_count_dim", 0)),
        )
    # Omitting checkpoint_path means "use the global resume checkpoint" during
    # initial trainer construction.  Passing None from an independent phase
    # head means "initialize from the configured base model" and must not fall
    # back to a checkpoint from an earlier phase.
    source_checkpoint = (
        args.checkpoint
        if checkpoint_path is _USE_ARGS_CHECKPOINT
        else checkpoint_path
    )
    load_info: Dict[str, Any] = {"vpt_state_loaded": False, "vpt_state_key_count": 0}
    if source_checkpoint:
        load_info = load_vpt_state_from_checkpoint(policy, source_checkpoint, device=device)
    include_value_head = str(args.rl_algorithm) == "ppo"
    selected = set_vpt_train_scope(policy, str(args.policy_train_scope), include_value_head=include_value_head)
    policy.train()
    print(
        json.dumps(
            {
                "policy_train_scope": str(args.policy_train_scope),
                "policy_backend": str(args.policy_backend),
                "rl_algorithm": str(args.rl_algorithm),
                "vpt_value_head_trainable": bool(include_value_head),
                "source_checkpoint": str(source_checkpoint or ""),
                "vpt_trainable_parameter_count": int(sum(param.numel() for param in vpt_trainable_parameters(policy, str(args.policy_train_scope), include_value_head=include_value_head))),
                "vpt_trainable_tensor_count": len(selected),
                **load_info,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return policy


def _pretrained_kl_enabled(args: argparse.Namespace) -> bool:
    return (
        float(args.pretrained_kl_coef) != 0.0
        and str(args.policy_train_scope) != "task_heads"
    )


def _resolve_pretrained_kl_device(args: argparse.Namespace, train_device: str) -> str:
    requested = str(args.pretrained_kl_device)
    if requested == "train":
        return str(train_device)
    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return requested


def _init_pretrained_kl_policy(args: argparse.Namespace, train_device: str) -> Optional[torch.nn.Module]:
    if not _pretrained_kl_enabled(args):
        return None
    device = _resolve_pretrained_kl_device(args, train_device)
    if str(device).startswith("cuda"):
        torch.cuda.set_device(torch.device(device))
    policy = load_policy(
        str(args.policy_backend),
        device=device,
        vpt_model_path=args.vpt_model_path,
        vpt_weights_path=args.vpt_weights_path,
        steve1_model_path=args.steve1_model_path,
        frozen=True,
    )
    print(
        json.dumps(
            {
                "pretrained_kl_reference": str(args.policy_backend),
                "pretrained_kl_device": str(device),
                "pretrained_kl_coef": float(args.pretrained_kl_coef),
                "pretrained_kl_coef_decay": float(
                    args.pretrained_kl_coef_decay
                ),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if str(train_device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.set_device(torch.device(train_device))
    return policy


def clone_policy_head(
    vpt_policy: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    parent_index: int,
) -> int:
    """Keep existing Adam state and initialize only a newly cloned head."""
    bank = task_head_bank(vpt_policy)
    index = bank.clone_head(parent_index)
    group = next(group for group in optimizer.param_groups if group.get("name") == "heads")
    critic_group = next((group for group in optimizer.param_groups if group.get("name") == "critic"), None)
    if critic_group is None:
        group["params"].extend(bank.heads[index].parameters())
    else:
        for name, param in bank.heads[index].named_parameters():
            (critic_group if name.startswith("value.") else group)["params"].append(param)
    return index


def load_optimizer_checkpoint(
    model_checkpoint: str | Path,
    optimizers: Mapping[str, torch.optim.Optimizer],
    *,
    device: str,
) -> Dict[str, Any]:
    candidate = _optimizer_checkpoint_for_model(model_checkpoint)
    checkpoint = torch.load(candidate, map_location=device)
    raw_states = checkpoint["optimizer_state_dicts"]
    for head, optimizer in optimizers.items():
        optimizer.load_state_dict(raw_states[head])
    return {
        "optimizer_resumed": True,
        "optimizer_checkpoint": str(candidate),
        "optimizer_loaded_heads": list(optimizers),
    }


def _optimizer_checkpoint_for_model(model_checkpoint: str | Path) -> Path:
    return Path(model_checkpoint).with_name("optimizer_latest.pt")
