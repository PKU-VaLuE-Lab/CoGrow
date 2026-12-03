"""One task-only model call, shared by the frozen and adaptive PPO arms."""
import json
import math
import shutil
from pathlib import Path

from cogrow import ROOT
from cogrow.planner import run_codex_json


def initial_weights(task, facts, metrics, rule, output, model, proxy, source=None, scene=None):
    keys = sorted(metrics)
    if source is None:
        folder = output / "reward_planner"
        evidence = folder / "evidence"
        evidence.mkdir(parents=True)
        if scene is None:
            raise ValueError("Pass --prior-scene with a pretraining reset image")
        shutil.copyfile(scene, evidence / "initial_scene.png")
        payload = dict(task=task, environment=facts, reward_rule=rule, available_metrics=keys)
        (evidence / "task.json").write_text(json.dumps(payload, indent=2))
        prompt = ("Inspect the two views of the initial scene and the supplied task facts. Design one fixed reward before any training. "
                  "Choose a potential Phi = sum(weight * metric) to help PPO reach native success. "
                  "Return JSON with a weights object and a short rationale. Use only the listed metrics, "
                  "nonnegative numeric weights summing to at most 1. Omitted metrics have weight zero. "
                  "The native reward coefficient is 1. You cannot change observations, actions, resets, "
                  "success, or PPO. Use only the provided task facts.")
        prompt += "\nTask facts:\n" + json.dumps(payload, indent=2)
        (folder / "prompt.txt").write_text(prompt)
        reply = run_codex_json(prompt, repo_root=ROOT, output_dir=folder, model=model,
                               reasoning_effort="max", proxy=proxy, timeout_seconds=900,
                               isolated_evidence_only=True)
        spec = dict(task=task, reward_rule=rule, available_metrics=keys, model=model,
                    scene_file="reward_planner/evidence/initial_scene.png", weights=reply["weights"], rationale=reply.get("rationale", ""))
    else:
        spec = json.loads(Path(source).read_text())
        if (spec["task"], spec["available_metrics"], spec["reward_rule"]) != (task, keys, rule):
            raise ValueError("Saved prior belongs to a different task or reward interface")
    weights = spec["weights"]
    if (not isinstance(weights, dict) or set(weights) - set(keys)
            or any(type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in weights.values())
            or sum(weights.values()) > 1 + 1e-12):
        raise ValueError("Invalid fixed potential weights")
    (output / "initial_ai_reward.json").write_text(json.dumps(spec, indent=2) + "\n")
    return {k: weights.get(k, 0.) for k in keys}
