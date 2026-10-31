"""Append budget to completed task-specific learners without rewriting their prefixes."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
FROZEN_V2 = ROOT / "runs/beat_online_weak_prior_sol_v2_candidate_20261019/source"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("v2", "arm_fm", "voyager"), required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--total-frames", type=int, default=1_000_000_000)
    parser.add_argument("--stop-after-frames", type=int)
    args = parser.parse_args()
    source, output = args.source_run.resolve(), args.output.resolve()
    original = json.loads((source / "manifest.json").read_text())
    if original["total_frames"] < 799_000_000:
        raise ValueError("The source run has not finished its 800M prefix")
    output.mkdir(parents=True, exist_ok=True)
    if not (output / "best_manifest.json").exists():
        shutil.copy2(source / "best_manifest.json", output / "best_manifest.json")
    config = copy.deepcopy(original.get("config_values") or
                           json.loads(Path(original["config"]).read_text()))
    config["total_frames"] = args.total_frames
    config_path = output / "config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    record = dict(source_run=str(source), prefix_frames=original["total_frames"],
                  target_frames=args.total_frames, model="gpt-6.1-sol", reasoning_effort="xhigh",
                  state_restoration="full optimizer/environment/RNG" if args.method == "v2"
                  else "policy only; optimizer/environment/RNG restarted",
                  schedule="linear tail of extended budget; 800M prefix unchanged",
                  note="An extension of the existing run, not a fresh uninterrupted 1B run.")
    (output / "continuation.json").write_text(json.dumps(record, indent=2) + "\n")
    if args.method == "v2":
        sys.path.insert(0, str(FROZEN_V2))
        from beat.craftax import online
        controller = dict(original["controller"])
        controller.update(config=str(config_path), output_dir=str(output), resume=True,
                          stop_after_frames=args.stop_after_frames,
                          model="gpt-6.1-sol", reasoning_effort="xhigh")
        snapshot = output / "recovery.msgpack"
        if not snapshot.exists():
            snapshot.symlink_to(source / "recovery.msgpack")
        original_read = online.read_recovery

        def read_with_extended_budget(path):
            payload = original_read(path)
            metadata = json.loads(payload["metadata"])
            if metadata["config_values"]["total_frames"] != args.total_frames:
                metadata["config_values"]["total_frames"] = args.total_frames
                metadata["codex_events"].append(dict(
                    event="budget_extended", total_frames=metadata["total_frames"],
                    previous_budget=800_000_000, target_budget=args.total_frames,
                    state_restoration="full optimizer/environment/RNG"))
            metadata["controller"] = controller
            payload["metadata"] = json.dumps(metadata)
            return payload

        online.read_recovery = read_with_extended_budget
        online.run(SimpleNamespace(**controller))
        return
    sys.path.insert(0, str(ROOT))
    resume = output / "manifest.json"
    if not resume.exists():
        resume = source / "manifest.json"
    if args.method == "arm_fm":
        from beat.craftax.baselines.arm_fm import train
        train.run(SimpleNamespace(config=str(config_path), task=args.task,
                                  machine=original["reward_machine"], output_dir=str(output),
                                  resume_manifest=str(resume)))
    else:
        from beat.craftax.baselines.voyager import train
        library = output / "skill_library.json"
        if not library.exists():
            shutil.copy2(original["method_adaptation"]["library"], library)
        train.main([
            "--task", args.task, "--config", str(config_path), "--skills", original["skills"],
            "--output-dir", str(output), "--resume-manifest", str(resume),
            "--library", str(library), "--planner-prior", original["planner_prior"],
            "--codex-model", "gpt-6.1-sol", "--codex-reasoning-effort", "xhigh",
            "--codex-proxy", os.environ.get("HTTPS_PROXY", "")])


if __name__ == "__main__":
    main()
