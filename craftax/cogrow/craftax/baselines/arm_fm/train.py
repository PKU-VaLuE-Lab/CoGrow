#!/usr/bin/env python3
"""Train a fixed ARM-FM on Full Craftax through the existing phase-conditioned PPO loop."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

from cogrow.craftax.baselines.arm_fm.arm_model import ArmFmActorCritic, initialize_arm_fm_params
from cogrow.craftax.baselines.arm_fm.embedding import state_embedding_matrix
from cogrow.craftax.baselines.arm_fm.machine import load_machine, machine_skills
from cogrow.craftax.baselines.arm_fm.runtime import phase_train_module


def _write_once(path: Path, content: str) -> None:
    """Materialize immutable run inputs without replacing an existing run."""

    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise FileExistsError(f"existing run input differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _annotate_manifest(
    output_dir: Path,
    *,
    machine_path: Path,
    machine: dict[str, Any],
) -> None:
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update({
        "method": "arm_fm_craftax_adaptation",
        "reward_machine": str(machine_path),
        "reward_machine_task": machine["task"],
        "reward_machine_state_ids": [state["id"] for state in machine["states"]],
        "state_embedding": machine["frozen_text_embedding"],
    })
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    config_path = Path(args.config).resolve()
    machine_path = Path(args.machine).resolve()
    output_dir = Path(args.output_dir).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    machine = load_machine(machine_path, expected_task=args.task or None)
    embedding = machine["frozen_text_embedding"]
    config_dimension = int(config.get("arm_fm_embedding_dimension", embedding["dimension"]))
    if config_dimension != int(embedding["dimension"]):
        raise ValueError("config and reward-machine embedding dimensions differ")
    if str(config.get("model_architecture", "first_layer_shared")) != "first_layer_shared":
        raise ValueError("ARM-FM requires the shared text-conditioned architecture")
    state_embeddings = state_embedding_matrix(machine)
    if len(state_embeddings) != len(machine["states"]):
        raise ValueError("state embedding count mismatch")

    skills_document = json.dumps(
        {
            "source": "ARM-FM fixed reward-machine state chain",
            "task": machine["task"],
            "skills": machine_skills(machine),
        },
        indent=2,
        sort_keys=True,
    ) + "\n"
    machine_document = json.dumps(machine, indent=2, sort_keys=True) + "\n"
    _write_once(output_dir / "inputs" / "runtime_skills.json", skills_document)
    _write_once(output_dir / "inputs" / "reward_machine.json", machine_document)
    skills_path = output_dir / "inputs" / "runtime_skills.json"

    phase_train = phase_train_module()
    original_network = phase_train.PhaseActorCritic
    original_initializer = phase_train.initialize_phase_params
    original_save_model = phase_train.save_model

    def make_network(
        *, action_dim: int, skill_count: int, layer_width: int, architecture: str,
    ) -> ArmFmActorCritic:
        del architecture
        if skill_count != len(state_embeddings):
            raise ValueError("phase runtime state count differs from reward machine")
        return ArmFmActorCritic(
            action_dim=action_dim,
            skill_count=skill_count,
            state_embeddings=state_embeddings,
            layer_width=layer_width,
        )

    def save_arm_model(
        path: Path,
        *,
        parameters: Any,
        model_config: dict[str, Any],
        metadata: dict[str, Any],
    ) -> str:
        annotated_config = dict(model_config)
        annotated_config.update({
            "method": "arm_fm_craftax_adaptation",
            "architecture": "shared_text_conditioned",
            "state_embedding_dimension": int(embedding["dimension"]),
            "reward_machine_state_ids": [state["id"] for state in machine["states"]],
        })
        annotated_metadata = dict(metadata)
        annotated_metadata.update({
            "reward_machine": str(machine_path),
            "reward_machine_task": machine["task"],
        })
        return original_save_model(
            path,
            parameters=parameters,
            model_config=annotated_config,
            metadata=annotated_metadata,
        )

    phase_train.PhaseActorCritic = make_network
    phase_train.initialize_phase_params = initialize_arm_fm_params
    phase_train.save_model = save_arm_model
    runtime_args = SimpleNamespace(
        config=str(config_path),
        skills=str(skills_path),
        output_dir=str(output_dir),
        resume_manifest=args.resume_manifest,
    )
    try:
        result = phase_train.run(runtime_args)
    finally:
        phase_train.PhaseActorCritic = original_network
        phase_train.initialize_phase_params = original_initializer
        phase_train.save_model = original_save_model
        _annotate_manifest(output_dir, machine_path=machine_path, machine=machine)
    result["reward_machine_task"] = machine["task"]
    return result


def check_only(args: argparse.Namespace) -> dict[str, Any]:
    """Check typed inputs and base-model initialization without making a run."""

    from flax import serialization
    import jax

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    machine = load_machine(Path(args.machine).resolve(), expected_task=args.task or None)
    embeddings = state_embedding_matrix(machine)
    if int(config.get("arm_fm_embedding_dimension", -1)) != len(embeddings[0]):
        raise ValueError("config and reward-machine embedding dimensions differ")
    checkpoint_path = Path(config["initial_checkpoint"])
    base = serialization.msgpack_restore(checkpoint_path.read_bytes())["params"]
    action_dim = int(base["params"]["Dense_3"]["kernel"].shape[-1])
    base_observation_size = int(base["params"]["Dense_0"]["kernel"].shape[0])
    network = ArmFmActorCritic(
        action_dim=action_dim,
        skill_count=len(embeddings),
        state_embeddings=embeddings,
        layer_width=int(config["layer_width"]),
    )
    parameters = initialize_arm_fm_params(
        network,
        jax.random.PRNGKey(0),
        base_observation_size,
        base,
    )
    text_weights = parameters["params"]["actor_input"]["kernel"][base_observation_size:]
    if bool(text_weights.any()):
        raise ValueError("ARM-FM text input must begin at zero under base initialization")
    result = {
        "event": "arm_fm_runtime_preflight_passed",
        "task": machine["task"],
        "state_count": len(embeddings),
        "embedding_dimension": len(embeddings[0]),
        "base_checkpoint": str(checkpoint_path),
        "action_dim": action_dim,
        "phase_runtime": str(phase_train_module().__file__),
    }
    print(json.dumps(result, sort_keys=True), flush=True)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--machine", required=True)
    parser.add_argument("--task", default="",
                        help="Optional expected task id; protects queue wiring")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume-manifest")
    parser.add_argument("--check-only", action="store_true",
                        help="Validate the machine/base model without creating a run")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.check_only:
        check_only(args)
        return 0
    result = run(args)
    print(json.dumps({
        "event": "arm_fm_run_complete",
        "task": result.get("reward_machine_task", ""),
        "status": result.get("status"),
        "total_frames": result.get("total_frames"),
    }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
