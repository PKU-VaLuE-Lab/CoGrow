"""Load the pipeline YAML into immutable configuration objects."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from .models import (
    AlgorithmConfig,
    ArgumentGroup,
    CodexConfig,
    EnvironmentConfig,
    PipelineConfig,
    PolicyConfig,
    RLConfig,
    RolloutWorkerConfig,
    RootEvaluationConfig,
    SelfEvolutionConfig,
    SpecModesConfig,
    TaskConfig,
    TrackingConfig,
    TrainerConfig,
    ValidationConfig,
)


def _root_evaluation(data: Mapping[str, Any]) -> RootEvaluationConfig:
    return RootEvaluationConfig(
        int(data["task_count"]),
        float(data["min_task_success_rate"]),
    )


def load_pipeline_config(path: str | Path) -> PipelineConfig:
    root = yaml.safe_load(
        Path(path).expanduser().resolve().read_text(encoding="utf-8")
    )
    rl = root["rl"]
    algorithm = rl["algorithm"]
    trainer = rl["trainer"]
    rollout = rl["rollout_worker"]
    environment = root["environment"]
    environment_name = environment["name"]
    environment = environment["profiles"][environment_name]
    task = root["task"]
    root_evaluation = task["root_evaluation"]
    validation = root["validation"]
    evolution = root["self_evolution"]
    policy = root["policy"]
    codex = root["codex"]
    tracking = root["tracking"]

    return PipelineConfig(
        rl=RLConfig(
            algorithm=AlgorithmConfig(
                algorithm["name"],
                ArgumentGroup(algorithm["arguments"]),
            ),
            trainer=TrainerConfig(
                trainer["name"],
                trainer["module"],
                ArgumentGroup(trainer["arguments"]),
            ),
            rollout_worker=RolloutWorkerConfig(
                rollout["name"],
                rollout["evaluation_module"],
                int(rollout["worker_capacity"]),
                ArgumentGroup(rollout["training"]),
                ArgumentGroup(rollout["evaluation"]),
            ),
        ),
        environment=EnvironmentConfig(
            environment_name,
            ArgumentGroup(environment["arguments"]),
            environment["options"],
        ),
        task=TaskConfig(
            task["name"],
            _root_evaluation(root_evaluation["unbenchmarked"]),
            {
                name: _root_evaluation(value)
                for name, value in root_evaluation[
                    "benchmark_profiles"
                ].items()
            },
        ),
        spec_modes=SpecModesConfig(
            root["spec_modes"]["implementations"]
        ),
        validation=ValidationConfig(
            int(validation["phase"]["episodes_per_stratum"]),
            int(validation["diagnostic"]["episodes"]),
            int(validation["repeat"]["episodes"]),
            int(validation["root"]["episodes"]),
            bool(validation["root"]["resume_existing"]),
        ),
        self_evolution=SelfEvolutionConfig(
            int(evolution["max_rounds"]),
            int(evolution["phase_switch_block_size"]),
            evolution.get("plateau_patience", 2),
            int(evolution.get("training_environment_step_budget", 0)),
            int(evolution.get("training_update_budget", 0)),
        ),
        policy=PolicyConfig(
            policy["backend"],
            policy["vpt_model_path"],
            policy["vpt_weights_path"],
            policy["steve1_model_path"],
        ),
        codex=CodexConfig(
            codex["model"],
            codex["reasoning_effort"],
            codex["foreign_proxy"],
            int(codex["timeout_seconds"]),
            bool(codex["allow_continue_training"]),
            bool(codex.get("allow_spec_revision", True)),
            int(codex["soft_training_step_budget"]),
        ),
        tracking=TrackingConfig(
            bool(tracking["enabled"]),
            tracking["project"],
            tracking["run_name"],
            tracking["run_id"],
            tracking["mode"],
            tracking["api_key_env"],
        ),
    )


def config_dict(value: Any) -> Any:
    if is_dataclass(value):
        return {
            field.name: config_dict(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, Mapping):
        return {
            str(key): config_dict(item)
            for key, item in value.items()
        }
    if isinstance(value, tuple):
        return [config_dict(item) for item in value]
    return value
